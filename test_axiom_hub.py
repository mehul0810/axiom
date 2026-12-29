"""Offline regressions for the public Hugging Face transport."""

import hashlib
import logging
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import axiom_hub as hub


REPO = "owner/model-4bit"
REV = "a" * 40
TEXT = {"config.json": b"{}", "model.safetensors": b"fixture", "tokenizer.json": b"{}"}


def sibling(name, data=b"{}"):
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    lfs = None
    if name.endswith(".safetensors"):
        lfs = SimpleNamespace(size=len(data), sha256=hashlib.sha256(data).hexdigest())
    return SimpleNamespace(rfilename=name, size=len(data), lfs=lfs, blob_id=blob)


class HubTests(unittest.TestCase):
    def setUp(self):
        client = patch.object(hub, "_hub")
        self.addCleanup(client.stop)
        self.sdk = client.start().return_value
        self.info = SimpleNamespace(id=REPO, sha=REV, gated=False, private=False,
                                    siblings=[sibling(*pair) for pair in TEXT.items()])
        self.api = self.sdk.HfApi.return_value
        self.api.model_info.return_value = self.info
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.stage = self.root / "stage"
        self.stage.mkdir()

    def test_public_metadata_filters_code_nested_files_and_binary_weights(self):
        self.info.siblings.extend(sibling(name) for name in (
            "README.md", "weights.bin", "model.py", "pytorch.pt", "aux/other.json",
            "tokenizer/other.json", "../escape.json", ".hidden.json", "chat_template.jinja",
            "tokenizer.model", "merges.txt",
        ))
        for kind in ("text", "vision"):
            plan = hub.plan_download(REPO, kind=kind)
            self.sdk.HfApi.assert_called_with(endpoint="https://huggingface.co", token=False)
            self.api.model_info.assert_called_with(REPO, revision=None, files_metadata=True,
                                                   token=False, timeout=20)
            self.assertEqual(set(plan["files"]), set(TEXT) | {"chat_template.jinja", "tokenizer.model", "merges.txt"})
            self.assertEqual(plan["revision"], REV)
            self.assertEqual(plan["size"], sum(map(len, TEXT.values())) + 6)
            self.assertIsNone(plan["files"]["model.safetensors"]["blob_id"])
            self.assertIsNone(plan["files"]["config.json"]["sha256"])
        self.sdk.hf_hub_download.assert_not_called()

    def test_image_keeps_component_weights_and_skips_duplicate_root_weights(self):
        required = {"tokenizer/tokenizer.json", "tokenizer/chat_template.jinja",
                    "vae/0.safetensors", "text_encoder/0.safetensors", "transformer/0.safetensors",
                    "transformer/model.safetensors.index.json"}
        self.info.siblings = [sibling(name) for name in required]
        plan = hub.plan_download(REPO, REV, kind="image")
        self.assertEqual(set(plan["files"]), required)
        self.info.siblings.extend(sibling(name) for name in (
            "flux-2-klein-4b.safetensors", "model_index.json", "scheduler/scheduler_config.json",
            "vae/unsafe.py", "transformer/other/unused.json", "samples/image.png",
        ))
        plan = hub.plan_download(REPO, REV, kind="image")
        self.assertEqual(set(plan["files"]), required | {"model_index.json", "scheduler/scheduler_config.json"})

    def test_text_only_plans_weights_and_indexes_consumed_by_mlx_lm(self):
        self.info.siblings.extend(sibling(name) for name in (
            "adapter_model.safetensors", "adapter_model.safetensors.index.json",
            "optimizer.safetensors", "model.safetensors.index.json", "model-00001-of-00002.safetensors",
        ))
        plan = hub.plan_download(REPO)
        self.assertEqual(set(plan["files"]), set(TEXT) | {
            "model.safetensors.index.json", "model-00001-of-00002.safetensors",
        })
        self.info.siblings = [sibling("config.json"), sibling("adapter_model.safetensors")]
        with self.assertRaisesRegex(ValueError, "weights"):
            hub.plan_download(REPO)

    def test_per_file_http_limit_checked_before_transfer_and_separate_from_total(self):
        weight = self.info.siblings[1]
        weight.size = weight.lfs.size = 50_000_000_000
        plan = hub.plan_download(REPO)
        self.assertGreater(plan["size"], weight.size)
        weight.size = weight.lfs.size = weight.size + 1
        with self.assertRaisesRegex(ValueError, "50 GB"):
            hub.plan_download(REPO)
        plan["files"]["model.safetensors"]["size"] += 1
        plan["size"] += 1
        with self.assertRaisesRegex(ValueError, "50 GB"):
            hub.download_plan(plan, self.stage)
        self.sdk.hf_hub_download.assert_not_called()
        files = {f"model-{number}.safetensors": dict(size=50_000_000_000, sha256="b" * 64)
                 for number in range(3)}
        with self.assertRaisesRegex(ValueError, "128 GiB"):
            hub.manifest_size(files)

    def test_invalid_input_causes_no_network_request(self):
        for repo in ("owner", "a/b/c", "../name", "owner/.", "a/b.git", "a/b..c", "a/模型",
                     "a/b?token=abc", "https://example.org/model", "a/b\n", "a/" + "b" * 97, None):
            with self.subTest(repo=repo), self.assertRaises(ValueError):
                hub.plan_download(repo)
        for revision in ("", "main", "../main", "abc123", "g" * 40, 123):
            with self.subTest(revision=revision), self.assertRaises(ValueError):
                hub.plan_download(REPO, revision)
        with self.assertRaises(ValueError):
            hub.plan_download(REPO, kind="code")
        self.sdk.HfApi.assert_not_called()

    def test_rejects_inaccessible_changed_incomplete_or_oversized_metadata(self):
        for changed in (dict(private=True), dict(gated="manual"), dict(sha="b" * 40),
                        dict(sha=None), dict(id="other/model"), dict(siblings=[sibling("config.json")]),
                        dict(siblings=[sibling("model.safetensors")]),
                        dict(siblings=self.info.siblings + [sibling("config.json")]),
                        dict(siblings=self.info.siblings + [sibling("CONFIG.json")]),
                        dict(siblings=[sibling("README.md")] * 4097)):
            with self.subTest(key=next(iter(changed))), patch.multiple(self.info, **changed):
                with self.assertRaises(ValueError):
                    hub.plan_download(REPO, REV)
        with self.assertRaises(ValueError):
            hub.plan_download(REPO, kind="image")
        self.info.siblings[1].lfs.size += 1
        with self.assertRaisesRegex(ValueError, "LFS"):
            hub.plan_download(REPO)

    def test_no_download_with_unsafe_or_unbounded_manifests(self):
        plan = hub.plan_download(REPO)
        meta = plan["files"]["config.json"]
        malformed = [{"config.json": dict(meta, **bad)} for bad in (
            dict(size=-1), dict(size=True), dict(size=hub.MAX_BYTES + 1), dict(blob_id=None),
            dict(sha256="a" * 64), dict(sha256="bogus", blob_id=None),
        )]
        malformed += [{name: meta} for name in (
            "../file.json", "vae/../file.json", "/file.json", "a\\b.json", "C:config.json",
            "vae//config.json", ".cache/key.json", "tokenizer.py", "model.bin", "file.json\n",
        )]
        malformed += [{}, {f"{n}.json": meta for n in range(hub.MAX_FILES + 1)}]
        for files in malformed:
            with self.assertRaises(ValueError):
                hub.download_plan(dict(plan, files=files, size=sum(m["size"] for m in files.values())), self.stage)
        for bad in (dict(revision=None), dict(size=1)):
            with self.assertRaises(ValueError):
                hub.download_plan(dict(plan, **bad), self.stage)
        self.sdk.hf_hub_download.assert_not_called()

    def test_pinned_public_download_verifies_both_hashes_and_removes_private_cache(self):
        plan = hub.plan_download(REPO)
        self.info.sha = "b" * 40
        events = []

        def transfer(**kwargs):
            self.assertEqual(events[-1][2], kwargs["filename"])
            self.assertEqual(kwargs["repo_id"], REPO)
            self.assertEqual(kwargs["revision"], REV)
            self.assertEqual(kwargs["endpoint"], "https://huggingface.co")
            self.assertIs(kwargs["token"], False)
            self.assertIs(kwargs["force_download"], True)
            self.assertEqual(kwargs["cache_dir"], self.stage.resolve() / ".cache")
            cache = kwargs["cache_dir"] / "huggingface"
            cache.mkdir(parents=True, exist_ok=True)
            dest = kwargs["local_dir"] / kwargs["filename"]
            dest.write_bytes(TEXT[kwargs["filename"]])
            return str(dest)

        self.sdk.hf_hub_download.side_effect = transfer
        hub.download_plan(plan, self.stage, progress=lambda *event: events.append(event))
        self.assertEqual(events, [(i, len(TEXT), name, len(data))
                                  for i, (name, data) in enumerate(TEXT.items(), 1)])
        self.assertEqual({p.name for p in self.stage.iterdir()}, set(TEXT))
        for name, data in TEXT.items():
            path = self.stage / name
            path.write_bytes(b"!" * len(data))
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                hub.verify_files(self.stage, plan["files"])
            path.write_bytes(data)

    def test_nested_verification_rejects_links_missing_extra_and_truncated_files(self):
        one = hub.plan_download(REPO)["files"]["config.json"]
        files = {"vae/config.json": one}
        folder = self.stage / "vae"
        folder.mkdir()
        leaf = folder / "config.json"
        with self.assertRaisesRegex(ValueError, "Missing"):
            hub.verify_files(self.stage, files)
        leaf.write_bytes(b"{")
        with self.assertRaisesRegex(ValueError, "size"):
            hub.verify_files(self.stage, files)
        leaf.write_bytes(b"{}")
        hub.verify_files(self.stage, files)
        extra = self.stage / "unknown"
        extra.mkdir()
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            hub.verify_files(self.stage, files)
        extra.rmdir()
        outside = self.root / "outside.json"
        leaf.rename(outside)
        for link in (os.symlink, os.link):
            link(outside, leaf)
            with self.assertRaises(ValueError):
                hub.verify_files(self.stage, files)
            leaf.unlink()
        folder.rmdir()
        folder.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            hub.verify_files(self.stage, files)

    def _shards(self):
        files = {}
        for name in ("unet/a.safetensors", "unet/b.safetensors", "vae/c.safetensors",
                     "vae/d.safetensors", "config.json"):
            path = self.stage / name
            path.parent.mkdir(exist_ok=True)
            data = name.encode()
            path.write_bytes(data)
            files[name] = dict(size=len(data), sha256=hashlib.sha256(data).hexdigest())
        return files

    def test_large_shards_share_a_bounded_pool_and_check_every_file(self):
        files = self._shards()
        verify = hub._verify_file
        barrier = threading.Barrier(3, timeout=5)
        owner = threading.current_thread()
        readers = set()
        seen = []
        lock = threading.Lock()

        def record(fd, leaf, name, meta):
            with lock:
                seen.append(name)
                if name.endswith(".safetensors"):
                    readers.add(threading.current_thread())
                else:
                    self.assertIs(threading.current_thread(), owner)
            if leaf in ("a.safetensors", "b.safetensors", "c.safetensors"):
                barrier.wait()
            return verify(fd, leaf, name, meta)

        with patch.object(hub, "_PARALLEL_SHARD_BYTES", 1), patch.object(hub, "_verify_file", record):
            hub.verify_files(self.stage, files)
        self.assertCountEqual(seen, files.keys())
        self.assertEqual(len(readers), 3)
        self.assertFalse(any(thread.is_alive() for thread in readers))
        with patch.object(hub, "ThreadPoolExecutor", side_effect=AssertionError("unexpected threads")):
            hub.verify_files(self.stage, files)

    def test_parallel_failure_joins_workers_before_closing_nested_directories(self):
        files = self._shards()
        verify = hub._verify_file
        (self.stage / "unet/a.safetensors").write_bytes(b"x" * files["unet/a.safetensors"]["size"])
        started = threading.Event()
        failed = threading.Event()
        finished = threading.Event()

        def verify_in_order(fd, leaf, name, meta):
            if name == "unet/b.safetensors":
                started.set()
                self.assertTrue(failed.wait(5))
            if name == "unet/a.safetensors":
                self.assertTrue(started.wait(5))
                try:
                    return verify(fd, leaf, name, meta)
                finally:
                    failed.set()
            identity = verify(fd, leaf, name, meta)
            if name == "unet/b.safetensors":
                finished.set()
            return identity

        with patch.object(hub, "_PARALLEL_SHARD_BYTES", 1), patch.object(hub, "_verify_file", verify_in_order):
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                hub.verify_files(self.stage, files)
        self.assertTrue(finished.is_set())

    def test_parallel_scan_rejects_replacement_of_already_verified_peer(self):
        files = self._shards()
        verify = hub._verify_file

        def replace(fd, leaf, name, meta):
            if name == "vae/c.safetensors":
                path = self.stage / "config.json"
                path.write_bytes(b"x" * files["config.json"]["size"])
            return verify(fd, leaf, name, meta)

        with patch.object(hub, "_PARALLEL_SHARD_BYTES", 1), patch.object(hub, "_verify_file", replace):
            with self.assertRaisesRegex(ValueError, "changed"):
                hub.verify_files(self.stage, files)

    def test_nonempty_or_linked_staging_rejected_before_transfer(self):
        plan = hub.plan_download(REPO)
        link = self.root / "link"
        link.symlink_to(self.stage, target_is_directory=True)
        with self.assertRaises(ValueError):
            hub.download_plan(plan, link)
        (self.stage / ".cache").symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            hub.download_plan(plan, self.stage)
        self.sdk.hf_hub_download.assert_not_called()

    def test_interrupted_transfers_do_not_expose_signed_urls(self):
        plan = hub.plan_download(REPO)

        def failure_with_retry_logs(*args, **kwargs):
            logging.getLogger("huggingface_hub.utils._http").warning("Set HF_TOKEN to authenticate")
            for logger in ("huggingface_hub.file_download", "httpx", "httpx2", "httpcore2.http11"):
                logging.getLogger(logger).warning("retry https://example.test/?signature=confidential")
            logging.getLogger("axiom").warning("unrelated diagnostic")
            raise OSError("signed URL contains confidential fields")

        self.api.model_info.side_effect = failure_with_retry_logs
        self.sdk.hf_hub_download.side_effect = failure_with_retry_logs
        for call, args in ((hub.plan_download, (REPO,)), (hub.download_plan, (plan, self.stage))):
            with self.assertLogs(level="DEBUG") as logs:
                with self.assertRaises(ValueError) as failure:
                    call(*args)
                logging.getLogger("httpx2").warning("restored")
            self.assertEqual(logs.output, ["WARNING:axiom:unrelated diagnostic", "WARNING:httpx2:restored"])
            self.assertNotIn("confidential", str(failure.exception))
        self.assertEqual(self.sdk.hf_hub_download.call_count, 1)


class SDKConfigurationTests(unittest.TestCase):
    def test_isolation_flags_precede_hub_use(self):
        sdk = SimpleNamespace(constants=SimpleNamespace(HF_HUB_DISABLE_XET=True))
        with patch.dict(os.environ), patch.dict(sys.modules, {"huggingface_hub": sdk}):
            self.assertIs(hub._hub(), sdk)
            for name in ("HF_HUB_DISABLE_XET", "HF_HUB_DISABLE_TELEMETRY",
                         "HF_HUB_DISABLE_IMPLICIT_TOKEN", "HF_HUB_DISABLE_PROGRESS_BARS"):
                self.assertEqual(os.environ[name], "1")
            self.assertEqual(os.environ["HF_DEBUG"], "0")
            sdk.constants.HF_HUB_DISABLE_XET = False
            with self.assertRaisesRegex(ValueError, "Restart"):
                hub._hub()
