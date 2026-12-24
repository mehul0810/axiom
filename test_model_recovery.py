"""Exercise recovery with a private library and a synthetic public Hub."""

from contextlib import ExitStack, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import axiom_hub as hub
import axiom_model_manager as manager
import axiom_models as models
import axiom_resources
from test_axiom_hub import sibling
from test_image_library import UNET, image_files

REV = "a" * 40
WEIGHT = "model.safetensors"
REPO = "owner/example"


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        stack.enter_context(patch.multiple(models, LOCAL=root, MODELS_DIR=root / "qwen-models",
                                           LIBRARY=root / "models", DEFAULTS=root / "defaults.json"))
        self.output = stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(patch.object(axiom_resources, "unified_memory_gb", return_value=16))
        self.files = {
            "config.json": b'{"model_type":"qwen3","max_position_embeddings":2048}',
            "tokenizer.json": b'{}',
            "tokenizer_config.json": b'{"chat_template":"{{ messages }}"}',
            WEIGHT: b"good weight",
        }
        sdk = stack.enter_context(patch.object(hub, "_hub")).return_value
        self.info = sdk.HfApi.return_value.model_info
        self.info.side_effect = self.describe
        self.transfer = sdk.hf_hub_download
        self.transfer.side_effect = self.fetch
        self.dest = models.LIBRARY / "mine"
        self.record = self.dest / "install.json"
        self.snapshot = self.dest / "snapshot"

    def describe(self, repo, *, revision, **kwargs):
        return SimpleNamespace(id=repo, sha=revision or REV, private=False, gated=False,
                               siblings=[sibling(*item) for item in self.files.items()])

    def fetch(self, *, filename, local_dir, **kwargs):
        path = Path(local_dir) / filename
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(self.files[filename])
        return path

    def install(self, kind="text"):
        manager.install(REPO, alias="mine", kind=kind)
        self.info.reset_mock()
        self.transfer.reset_mock()

    def test_preview_repair_and_noop_check_fresh_metadata_and_keep_defaults(self):
        self.install()
        models.set_default("chat", "mine")
        defaults = models.DEFAULTS.read_bytes()
        weight = self.snapshot / WEIGHT
        weight.write_bytes(b"fake weight")
        entry = json.loads(self.record.read_text())
        entry["files"][WEIGHT]["sha256"] = hashlib.sha256(weight.read_bytes()).hexdigest()
        self.record.write_text(json.dumps(entry))
        original = self.record.read_bytes()
        with patch.object(sys, "argv", ["models", "repair", "mine", "--dry-run"]):
            manager.main()
        self.info.assert_called_once_with(REPO, revision=REV, token=False, files_metadata=True, timeout=20)
        self.transfer.assert_not_called()
        self.assertIn(WEIGHT, self.output.getvalue())
        self.assertEqual(weight.read_bytes(), b"fake weight")
        self.assertEqual(self.record.read_bytes(), original)
        self.assertEqual(list(models.LIBRARY.iterdir()), [self.dest])
        manager.repair("mine")
        self.transfer.assert_called_once()
        self.assertEqual(self.transfer.call_args.kwargs["filename"], WEIGHT)
        self.assertEqual(self.transfer.call_args.kwargs["revision"], REV)
        self.assertIs(self.transfer.call_args.kwargs["token"], False)
        self.assertEqual(weight.read_bytes(), self.files[WEIGHT])
        self.assertEqual(models.DEFAULTS.read_bytes(), defaults)
        self.assertEqual(models.resolve_model_path(capability="chat")[0], "mine")
        backup, = models.LIBRARY.glob(".repair-mine-*")
        self.assertEqual((backup / "snapshot" / WEIGHT).read_bytes(), b"fake weight")
        self.assertEqual((backup / "install.json").read_bytes(), original)
        self.transfer.reset_mock()
        directory = self.dest.stat()
        manager.repair("mine")
        self.transfer.assert_not_called()
        self.assertTrue(os.path.samestat(directory, self.dest.stat()))

    def test_busy_model_slot_prevents_publishing_a_repair(self):
        self.install()
        weight = self.snapshot / WEIGHT
        weight.write_bytes(b"damaged")
        busy = axiom_resources.ModelSlot(directory=models.LOCAL)
        busy.acquire()
        try:
            with self.assertRaisesRegex(RuntimeError, "busy"):
                manager.repair("mine")
        finally:
            busy.release()
        self.assertEqual(weight.read_bytes(), b"damaged")
        self.assertEqual(list(models.LIBRARY.iterdir()), [self.dest])
        manager.repair("mine")
        self.assertEqual(weight.read_bytes(), self.files[WEIGHT])

    def test_rebuild_damaged_record_and_missing_vision_snapshot(self):
        self.files.update({"preprocessor_config.json": b"{}",
                           "config.json": b'{"model_type":"qwen2_5_vl","vision_config":{"depth":4}}'})
        self.install("vision")
        original = self.record.read_bytes()
        self.record.write_text(json.dumps({**json.loads(original), "files": {"../bad": {}}, "vision": False}))
        manager.repair("mine")
        self.transfer.assert_not_called()
        self.assertEqual(json.loads(self.record.read_bytes()), json.loads(original))
        self.record.write_text(json.dumps({**json.loads(original), "vision": 1}))
        manager.repair("mine")
        self.assertIs(json.loads(self.record.read_text())["vision"], True)
        self.transfer.assert_not_called()
        self.snapshot.rename(models.LOCAL / "missing")
        manager.repair("mine")
        self.assertCountEqual([call.kwargs["filename"] for call in self.transfer.call_args_list], self.files)
        self.assertEqual(models.resolve_model_path("mine", capability="vision")[1], self.snapshot)

    def test_image_repairs_only_selected_variant_and_rechecks_tensor_header(self):
        self.files = image_files()
        self.files["unet/diffusion_pytorch_model.safetensors"] = self.files[UNET]
        self.install("image")
        (self.snapshot / UNET).unlink()
        manager.repair("mine")
        self.transfer.assert_called_once()
        self.assertEqual(self.transfer.call_args.kwargs["filename"], UNET)
        self.assertEqual(models.resolve_model_path("mine")[2]["family"], "sd")
        original = (self.snapshot / UNET).read_bytes()
        self.files[UNET] = b"bad tensor"
        with self.assertRaisesRegex(ValueError, "header"):
            manager.repair("mine")
        self.assertEqual((self.snapshot / UNET).read_bytes(), original)

    def test_catalog_image_reconstructs_missing_record_but_rejects_conflicting_pin(self):
        key = "flux2-klein-4b-q4"
        spec = models.load_registry()["models"][key]
        self.files = {"tokenizer/" + name: b"{}" for name in
                      ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")}
        for part in ("text_encoder", "transformer", "vae"):
            self.files[part + "/model.safetensors.index.json"] = b'{"weight_map":{"x":"0.safetensors"}}'
            self.files[part + "/0.safetensors"] = b"data"
        manager.install(key)
        manifest = models.LIBRARY / key / "install.json"
        original = manifest.read_bytes()
        manifest.unlink()
        self.transfer.reset_mock()
        manager.repair(key)
        self.transfer.assert_not_called()
        self.assertEqual(models.resolve_model_path(key)[2]["revision"], spec["revision"])
        manifest.write_text("{")
        manager.repair(key)
        self.transfer.assert_not_called()
        self.assertEqual(json.loads(manifest.read_bytes()), json.loads(original))
        manifest.write_text(json.dumps({**json.loads(original), "revision": REV}))
        self.info.reset_mock()
        with self.assertRaises(ValueError):
            manager.repair(key)
        self.info.assert_not_called()

    def test_pinned_missing_directory_cache_and_frozen_digest(self):
        key = "qwen35-2b"
        dest = models.MODELS_DIR / key
        hashes = {name: hashlib.sha256(data).hexdigest() for name, data in self.files.items()}
        digest = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        models.pinned_snapshot(key)  # Load the frozen verifier's import path.
        with patch.object(models, "pinned_snapshot", return_value=(REV, digest)):
            manager.repair(key, dry_run=True)
            self.assertFalse(models.MODELS_DIR.exists())
            self.assertFalse(any(call.kwargs["filename"] == WEIGHT for call in self.transfer.call_args_list))
            manager.repair(key)
            self.assertEqual(models.resolve_model_path(key)[1], dest)
            (dest / ".cache").mkdir()
            (dest / ".cache/note").write_bytes(b"retain")
            (dest / WEIGHT).unlink()
            with self.assertRaisesRegex(ValueError, "models repair qwen35-2b --dry-run"):
                manager.install(key)
            with patch.dict(self.files, {WEIGHT: b"wrong"}), self.assertRaisesRegex(ValueError, "pinned"):
                manager.repair(key)
            self.assertFalse((dest / WEIGHT).exists())
            self.transfer.reset_mock()
            manager.repair(key)
            self.transfer.assert_called_once()
            models.verify_pinned(key, dest)
            backup, = models.MODELS_DIR.glob(".repair-*")
            self.assertEqual((backup / ".cache/note").read_bytes(), b"retain")

    def test_legacy_unknown_and_ambiguous_sources_are_never_downloaded(self):
        (models.MODELS_DIR / "qwen35-9b").mkdir(parents=True)
        for key in ("../test", "qwen35-9b", "qwen25-vl-3b", "unknown"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                manager.repair(key)
        self.info.assert_not_called()
        self.install()
        entry = json.loads(self.record.read_text())
        for bad in ({"revision": None}, {"version": True}, {"repo": "../bad"}, {"key": "other"}, {"kind": []}):
            self.record.write_text(json.dumps({**entry, **bad}))
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                manager.repair("mine")
        self.record.write_text("{")
        with self.assertRaises(ValueError):
            manager.repair("mine")
        self.info.assert_not_called()

    def test_links_unknown_files_and_concurrent_changes_leave_original(self):
        self.install()
        weight = self.snapshot / WEIGHT
        outside = models.LOCAL / "outside"
        weight.rename(outside)
        for link in (os.link, os.symlink):
            link(outside, weight)
            with self.assertRaises(ValueError):
                manager.repair("mine")
            weight.unlink()
        for extra in (self.dest / "note", self.snapshot / "unlisted.json"):
            extra.write_bytes(b"untouched")
            with self.assertRaises(ValueError):
                manager.repair("mine")
            self.assertEqual(extra.read_bytes(), b"untouched")
            extra.unlink()
        self.transfer.assert_not_called()
        def concurrent_edit(**kwargs):
            weight.write_bytes(b"saved by another process")
            return self.fetch(**kwargs)
        self.transfer.side_effect = concurrent_edit
        with self.assertRaisesRegex(ValueError, "changed"):
            manager.repair("mine")
        self.assertEqual(weight.read_bytes(), b"saved by another process")
        self.assertEqual(outside.read_bytes(), self.files[WEIGHT])
        self.assertEqual(list(models.LIBRARY.iterdir()), [self.dest])

    def test_disk_transfer_and_publication_errors_preserve_snapshot(self):
        self.install()
        original = self.record.read_bytes()
        weight = self.snapshot / WEIGHT
        weight.write_bytes(b"corrupt")
        with patch.object(manager.shutil, "disk_usage", return_value=SimpleNamespace(free=1)), \
             self.assertRaisesRegex(ValueError, "disk"):
            manager.repair("mine")
        self.transfer.assert_not_called()
        def corrupted(**kwargs):
            path = self.fetch(**kwargs)
            path.write_bytes(b"fake weight")
            return path
        for failure, error in ((KeyboardInterrupt, KeyboardInterrupt), (corrupted, ValueError)):
            self.transfer.side_effect = failure
            with self.assertRaises(error):
                manager.repair("mine")
        self.transfer.side_effect = self.fetch
        with patch.object(manager.recovery, "publish", side_effect=OSError), self.assertRaises(OSError):
            manager.repair("mine")
        self.assertEqual(weight.read_bytes(), b"corrupt")
        self.assertEqual(self.record.read_bytes(), original)
        self.assertEqual(list(models.LIBRARY.iterdir()), [self.dest])
