"""Public discovery without a token or model weights, and fully offline local choices."""

from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import axiom_discovery as discovery
import axiom_hub as hub
import axiom_memory as memory
import axiom_model_manager as manager
import axiom_models as models
import axiom_resources
from test_axiom_hub import sibling
from test_image_library import image_files, tensor


REPO = "owner/qwen"
REV = "d" * 40


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        stack.enter_context(patch.multiple(models, LOCAL=root, MODELS_DIR=root / "qwen-models",
                                           LIBRARY=root / "models", DEFAULTS=root / "defaults.json"))
        self.ram = stack.enter_context(patch.object(axiom_resources, "unified_memory_gb", return_value=16))
        self.disk = stack.enter_context(patch.object(discovery.shutil, "disk_usage",
                                                     return_value=SimpleNamespace(free=32 * memory.GIB)))
        self.sdk = stack.enter_context(patch.object(hub, "_hub")).return_value
        self.api = self.sdk.HfApi.return_value
        self.files = {
            "config.json": b'{"model_type":"qwen3","quantization":{"bits":4}}',
            "tokenizer_config.json": b'{"chat_template":"chat"}', "tokenizer.json": b"{}",
            "model.safetensors": b"weight",
        }
        self.api.model_info.return_value = self.metadata()
        self.sdk.hf_hub_download.side_effect = self.download

    def metadata(self, **values):
        fields = dict(id=REPO, sha=REV, private=False, gated=False, disabled=False, library_name="mlx",
                      pipeline_tag="text-generation", config={"model_type": "qwen3", "quantization_config": {"bits": 4}},
                      tags=["license:apache-2.0"], downloads=5, siblings=[sibling(*item) for item in self.files.items()])
        return SimpleNamespace(**{**fields, **values})

    def download(self, *, filename, local_dir, token, revision, **kwargs):
        self.assertIs(token, False)
        self.assertEqual(revision, REV)
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.files[filename])
        return target

    def cli(self, *args):
        out = io.StringIO()
        with patch.object(sys, "argv", ["models", *args, "--json"]), redirect_stdout(out):
            manager.main()
        return json.loads(out.getvalue())

    def test_anonymous_search_is_bounded_filters_and_deduplicates(self):
        self.api.list_models.return_value = iter([
            self.metadata(private=True), self.metadata(gated="manual"), self.metadata(disabled=True),
            self.metadata(id="other/model", tags=["lora"]), self.metadata(id="bad/username\n"),
            self.metadata(id="other/model", pipeline_tag="automatic-speech-recognition"),
            self.metadata(id="other/model", pipeline_tag="text-to-image"), self.metadata(sha="main"),
            self.metadata(), self.metadata(), self.metadata(id="too/many"),
        ])
        rows = self.cli("search", "query", "--limit", "2", "--kind", "text")
        self.assertEqual([r["repo"] for r in rows], [REPO])
        self.assertEqual(rows[0]["status"], "unverified")
        self.assertEqual(rows[0]["license"], "apache-2.0")
        self.sdk.HfApi.assert_called_once_with(endpoint=hub.ENDPOINT, token=False)
        kwargs = self.api.list_models.call_args.kwargs
        self.assertEqual((kwargs["search"], kwargs["limit"]), ("query", 10))
        self.assertIs(kwargs["token"], False)
        self.api.model_info.assert_not_called()
        self.sdk.hf_hub_download.assert_not_called()

    def test_invalid_options_and_offline_keys_cannot_reach_hub(self):
        for query, limit in [("q", 0), ("q", 21), (" ", 1), ("bad\nquery", 2), ("q" * 121, 2)]:
            with self.assertRaises(ValueError):
                discovery.search(query, limit=limit)
        for name, rev in [("../secret", None), ("owner/model", "main"), ("a/b/c", None),
                          ("mlx-community/Qwen3.5-4B-4bit", REV)]:
            with self.assertRaises(ValueError):
                discovery.public_info(name, rev)
        row = self.cli("info", "qwen35-4b")
        self.assertEqual(row["status"], "catalog estimate")
        self.assertEqual(row["budget_gib"], 12)
        self.sdk.HfApi.assert_not_called()

    def test_search_transport_failure_redacts_urls_and_control_characters(self):
        self.api.list_models.side_effect = OSError("https://example.org/?token=private")
        with self.assertRaisesRegex(ValueError, "OSError") as caught:
            discovery.search("example")
        self.assertNotIn("private", str(caught.exception))
        self.api.list_models.side_effect = None
        self.api.list_models.return_value = [self.metadata(tags=["license:x\x1b[31m"])]
        self.assertIsNone(discovery.search("example")[0]["license"])

    def test_public_info_shares_one_pinned_listing_and_does_not_fetch_weights(self):
        row = self.cli("info", REPO, "--revision", REV)
        self.api.model_info.assert_called_once_with(REPO, revision=REV, files_metadata=True, token=False, timeout=20)
        self.assertEqual(row["status"], "preflight passed")
        self.assertEqual((row["architecture"], row["precision"], row["revision"]), ("qwen3", "4-bit", REV))
        self.assertEqual(row["disk_required_bytes"], sum(map(len, self.files.values())) + memory.GIB)
        self.assertEqual({c.kwargs["filename"] for c in self.sdk.hf_hub_download.call_args_list},
                         {"config.json", "tokenizer_config.json"})
        self.assertFalse(models.LIBRARY.exists())

    def test_public_info_prefers_checksum_verified_model_config_over_hub_summary(self):
        stale = {"model_type": "llama", "quantization_config": {"bits": 8}, "dtype": "float32"}
        for summary, fields, precision in [
            ({}, {"quantization": {"bits": 4}}, "4-bit"),
            (stale, {"quantization": {"bits": 4}}, "4-bit"),
            (stale, {"torch_dtype": "bfloat16"}, "bfloat16"),
            (stale, {}, "8-bit"),
        ]:
            with self.subTest(summary=summary, fields=fields):
                self.files["config.json"] = json.dumps({"model_type": "qwen3", **fields}).encode()
                self.api.model_info.return_value = self.metadata(config=summary)
                row = self.cli("info", REPO)
                self.assertEqual(row["status"], "preflight passed")
                self.assertEqual((row["architecture"], row["precision"]), ("qwen3", precision))
        verified = {}
        plan, properties, _ = manager.preview(REPO, REV, "text", {}, verified_config=verified)
        self.assertEqual(verified, {"model_type": "qwen3"})
        self.assertNotIn("model_type", plan)
        self.assertEqual(set(properties), {"max_context", "vision"})
        self.ram.return_value = 4
        row = self.cli("info", REPO)
        self.assertEqual((row["status"], row["architecture"]), ("preflight failed", "qwen3"))
        self.assertFalse(models.LIBRARY.exists())

    def test_reused_listing_cannot_bypass_identity_or_access_checks(self):
        for change in ({"sha": "a" * 40}, {"id": "someone/else"}, {"gated": True},
                       {"disabled": True}, {"private": True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                hub.plan_download(REPO, REV, info=self.metadata(**change))
        self.sdk.HfApi.assert_not_called()

    def test_image_metadata_and_unsupported_or_oversized_exports(self):
        self.files = image_files()
        self.api.model_info.return_value = self.metadata(library_name="diffusers", pipeline_tag="text-to-image",
                                                         config={}, tags=[], safetensors=SimpleNamespace(parameters={"F32": 32}))
        row = self.cli("info", REPO, "--width", "384", "--height", "384")
        self.assertEqual((row["backend"], row["architecture"], row["dimensions"]), ("diffusers", "sd", [384, 384]))
        self.assertEqual(row["precision"], "F32 (Hub tensors)")
        weight = next(f for f in self.api.model_info.return_value.siblings if f.rfilename.startswith("unet/")
                      and f.lfs)
        weight.size = weight.lfs.size = 24 * memory.GIB
        row = self.cli("info", REPO)
        self.assertIn("12 GiB budget", row["reason"])
        self.assertEqual(row["status"], "preflight failed")
        self.api.model_info.return_value = self.metadata(siblings=[sibling("adapter.safetensors")])
        self.assertEqual(self.cli("info", REPO)["status"], "preflight failed")
        self.assertFalse(any(c.kwargs["filename"].endswith(".safetensors")
                             for c in self.sdk.hf_hub_download.call_args_list))

    def test_recommend_uses_task_eligibility_memory_disk_and_local_defaults_offline(self):
        with redirect_stdout(io.StringIO()):
            manager.install(REPO, alias="tiny")
        models.set_default("chat", "tiny")
        before = models.DEFAULTS.read_bytes()
        self.sdk.reset_mock()
        info = self.cli("info", "tiny")
        self.assertEqual((info["status"], info["precision"], info["defaults"]), ("verified files", "4-bit", ["chat"]))
        self.assertNotIn("_snapshot_id", info)
        rows = self.cli("recommend", "--for", "chat")
        self.assertEqual(rows[0]["key"], "tiny")
        for task in ("agent", "code"):
            self.assertEqual(max(r["context"] for r in self.cli("recommend", "--for", task)), 8192)
        self.assertNotIn("tiny", {r["key"] for r in self.cli("recommend", "--for", "vision")})
        image = self.cli("recommend", "--for", "image", "--width", "1024", "--height", "1024")
        self.assertEqual([r["key"] for r in image], ["flux2-klein-4b-q4"])
        self.disk.return_value.free = 1
        self.assertEqual([r["key"] for r in self.cli("recommend", "--for", "chat")], ["tiny"])
        self.assertEqual(models.DEFAULTS.read_bytes(), before)
        (models.LIBRARY / "tiny/snapshot/model.safetensors").unlink()
        self.assertEqual(self.cli("recommend", "--for", "chat"), [])
        self.sdk.HfApi.assert_not_called()

    def test_imported_identity_stays_offline_and_does_not_reveal_the_source(self):
        with tempfile.TemporaryDirectory() as dirname:
            source = Path(dirname).resolve()
            for name, data in self.files.items():
                (source / name).write_bytes(tensor() if name.endswith(".safetensors") else data)
            with patch.object(sys, "argv", ["models", "import", str(source), "--as", "private"]), \
                    redirect_stdout(io.StringIO()):
                manager.main()
        for row in (self.cli("info", "private"), self.cli("recommend", "--for", "agent")[0]):
            self.assertEqual((row["source"], row["repo"]), ("local", "local:private"))
            self.assertNotIn(str(source), json.dumps(row))
        self.sdk.HfApi.assert_not_called()


if __name__ == "__main__":
    unittest.main()
