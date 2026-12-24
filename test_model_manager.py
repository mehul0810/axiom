"""End-to-end model library tests with a temporary home and a synthetic public Hub."""

from contextlib import ExitStack, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import axiom_hub as hub
import axiom_model_manager as manager
import axiom_models as models


class ModelLibraryTests(unittest.TestCase):
    def test_help_lists_model_commands_without_downloading(self):
        for args, phrase in ((["help"], "models"), (["help", "models"], "download"),
                             (["help", "models", "download"], "--dry-run")):
            result = subprocess.run([str(models.ROOT / "axiom"), *args],
                                    env={"AXIOM_CHAT_PYTHON": sys.executable, "PATH": "/usr/bin:/bin"},
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(phrase, result.stdout)

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        stack.enter_context(patch.multiple(models, LOCAL=root, MODELS_DIR=root / "qwen-models",
                                           LIBRARY=root / "models", DEFAULTS=root / "defaults.json"))
        stack.enter_context(redirect_stdout(io.StringIO()))
        self.repo = "owner/Qwen-Test"
        self.files = {
            "config.json": b'{"model_type":"qwen3","max_position_embeddings":2048}',
            "tokenizer.json": b'{}',
            "tokenizer_config.json": b'{"chat_template":"{{ messages }}"}',
            "model.safetensors": b"test weight",
        }
        self.transfers = []
        self.api = stack.enter_context(patch.object(hub, "plan_download", side_effect=self.plan))
        stack.enter_context(patch.object(hub, "download_plan", side_effect=self.download))

    def plan(self, repo, revision=None, *, kind):
        files = {name: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                 for name, data in self.files.items()}
        return dict(repo=repo, revision=revision or "a" * 40, files=files, size=hub.manifest_size(files))

    def download(self, plan, folder, *, progress=None):
        for filename in plan["files"]:
            self.transfers.append(filename)
            target = folder / filename
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(self.files[filename])
        hub.verify_files(folder, plan["files"])

    def test_install_once_and_select_independently(self):
        manager.install(self.repo, alias="small")
        self.assertFalse(models.DEFAULTS.exists())
        self.api.reset_mock()
        self.assertEqual(manager.install(self.repo), "small")
        self.assertEqual(manager.install("small"), "small")
        self.api.assert_not_called()
        models.set_default("agent", "small")
        self.assertEqual(models.get_model(capability="chat")[0], "qwen35-4b")
        key, path, spec = models.resolve_model_path(None, capability="agent")
        self.assertEqual((key, spec["max_context"], spec["revision"]), ("small", 2048, "a"*40))
        self.assertEqual(models.resolve_model_path(self.repo, capability="code")[1], path)
        self.assertEqual(models.get_model("qwen35-2b", capability="agent")[0], "qwen35-2b")
        self.assertEqual(models.get_model(capability="agent")[0], "small")
        for incompatible in ("vision", "image"):
            with self.assertRaises(ValueError):
                models.set_default(incompatible, "small")
        self.assertEqual(json.loads(models.DEFAULTS.read_text()), {"agent": "small"})
        self.assertEqual(models.set_default("agent", None), "qwen35-4b")
        self.assertEqual(len([x for x in models.list_models() if x["installed"]]), 1)

    def test_failed_or_interrupted_transfer_cannot_replace_anything(self):
        manager.install(self.repo, alias="existing")
        models.set_default("chat", "existing")
        original = models.DEFAULTS.read_bytes()
        for error in (KeyboardInterrupt(), OSError("disk full")):
            def interrupted(plan, folder, **kwargs):
                if "model.safetensors" in plan["files"]:
                    (folder / "partial").write_bytes(b"partial")
                    raise error
                self.download(plan, folder)
            with patch.object(hub, "download_plan", side_effect=interrupted), self.assertRaises(type(error)):
                manager.install("other/test", alias="new")
            self.assertEqual(list(models.LIBRARY.iterdir()), [models.LIBRARY / "existing"])
            self.assertEqual(models.DEFAULTS.read_bytes(), original)
        with self.assertRaises(ValueError):
            manager.install("other/test", alias="existing")
        self.assertEqual(models.resolve_model_path()[0], "existing")

    def test_preview_and_incompatible_snapshots_never_fetch_weights(self):
        manager.install(self.repo, dry_run=True)
        for bad in (b'{"model_type":"bad"}', b'{"model_type":"qwen3","model_file":"bad.py"}',
                    b'{"model_type":"qwen3","max_position_embeddings":"unspecified"}'):
            with patch.dict(self.files, {"config.json": bad}), self.assertRaises(ValueError):
                manager.install(self.repo)
        with patch.dict(self.files, {"tokenizer_config.json": b"{}"}), self.assertRaises(ValueError):
            manager.install(self.repo)
        with self.assertRaises(ValueError):
            manager.install(self.repo, kind="vision")
        with patch.object(manager.shutil, "disk_usage", return_value=SimpleNamespace(free=1)), self.assertRaises(ValueError):
            manager.install(self.repo)
        self.assertNotIn("model.safetensors", self.transfers)

    def test_tampered_files_and_untrusted_manifests_fail_closed(self):
        manager.install(self.repo, alias="small")
        models.set_default("code", "small")
        root = models.LIBRARY / "small"
        weight = root / "snapshot/model.safetensors"
        weight.write_bytes(b"fake weight")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            models.resolve_model_path(capability="code")
        metadata = root / "install.json"
        record = json.loads(metadata.read_text())
        for changes in ({"max_context": None}, {"kind": "image"}, {"files": {"../outside": {}}}):
            metadata.write_text(json.dumps({**record, **changes}))
            with self.assertRaises(ValueError):
                models.resolve_model_path(capability="code")
            self.assertEqual(models.get_model(capability="chat")[0], "qwen35-4b")

    def test_pinned_catalog_and_unsafe_names_cannot_be_shadowed(self):
        for key in ("qwen35-4b", "../test", "test/path", "BAD", ".", "a"*81):
            with self.assertRaises(ValueError):
                manager.install(self.repo, alias=key)
        with self.assertRaises(ValueError):
            manager.install("qwen35-2b", revision="a"*40)
        self.api.assert_not_called()
        with self.assertRaisesRegex(ValueError, "image export"):
            manager.install("another/image", kind="image")
        self.api.assert_called_once_with("another/image", None, kind="image")
        self.assertEqual(self.transfers, [])
        models.LIBRARY.mkdir()
        (models.LIBRARY / "test").symlink_to(models.LOCAL)
        with self.assertRaises(ValueError):
            manager.install(self.repo, alias="test")
        self.assertFalse((models.LOCAL / "snapshot").exists())

    def test_vision_role_and_incomplete_shards(self):
        self.files.update({"preprocessor_config.json": b"{}",
                           "config.json": b'{"model_type":"qwen2_5_vl","vision_config":{"depth":4}}'})
        with patch.dict(self.files, {"model.safetensors.index.json": b'{"weight_map":{"a":"missing.safetensors"}}'}):
            with self.assertRaisesRegex(ValueError, "shards"):
                manager.install(self.repo, kind="vision")
        manager.install(self.repo, kind="vision", alias="eye")
        self.assertEqual(models.set_default("vision", "eye"), "eye")
        with self.assertRaises(ValueError):
            models.resolve_model_path("eye", capability="agent")

    def test_image_selection_rejects_mismatched_revision_even_on_list(self):
        key = "flux2-klein-4b-q4"
        self.files = {"tokenizer/" + name: b"{}" for name in
                      ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")}
        for component in ("text_encoder", "transformer", "vae"):
            self.files[component + "/model.safetensors.index.json"] = b'{"weight_map":{"x":"0.safetensors"}}'
            self.files[component + "/0.safetensors"] = b"data"
        manager.install(key)
        self.assertEqual(models.resolve_model_path(capability="image")[0], key)
        record = models.LIBRARY / key / "install.json"
        record.write_text(json.dumps({**json.loads(record.read_text()), "revision":"b"*40}))
        self.assertFalse(next(item["installed"] for item in models.list_models() if item["key"] == key))
        with self.assertRaises(ValueError):
            models.resolve_model_path(key)
