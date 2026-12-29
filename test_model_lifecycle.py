"""Offline lifecycle checks against a private, disposable model library."""

from contextlib import redirect_stdout
import hashlib
import io
import json
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import axiom_hub as hub
import axiom_import
import axiom_lifecycle as library
import axiom_model_manager as manager
import axiom_models as models
import axiom_recovery as recovery
import axiom_resources
import test_model_manager
from test_image_library import image_files, tensor, UNET


CURRENT = "a" * 40
NEXT = "b" * 40
WEIGHT = "model.safetensors"


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_model_manager.ModelLibraryTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.files = self.fixture.files
        self.files[WEIGHT] = tensor()
        self.current = models.LIBRARY / "mine"
        self.archive = models.LOCAL / "model-archive"
        capacity = patch.object(axiom_resources, "unified_memory_gb", return_value=16)
        capacity.start()
        self.addCleanup(capacity.stop)

    def install(self, kind="text"):
        manager.install(self.fixture.repo, alias="mine", kind=kind)
        self.fixture.api.reset_mock()
        self.fixture.transfers.clear()

    def cli(self, *args):
        out = io.StringIO()
        with patch.object(sys, "argv", ["models", *args]), redirect_stdout(out):
            manager.main()
        return out.getvalue()

    def test_remove_and_restore_with_offline_storage_accounting(self):
        self.assertEqual(json.loads(self.cli("storage", "--json"))["total_bytes"], 0)
        self.assertFalse(self.archive.exists())
        self.install()
        size = sum(item.stat().st_size for item in self.current.rglob("*") if item.is_file())
        original = self.current.stat()
        self.cli("remove", "mine", "--dry-run")
        self.assertFalse(self.archive.exists())
        out = self.cli("remove", "mine")
        self.assertFalse(self.current.exists())
        report = json.loads(self.cli("storage", "--json"))
        self.assertEqual((report["total_bytes"], report["retained_bytes"]), (size, size))
        row, = report["models"]
        self.assertEqual(row["state"], "removed")
        self.assertIn(row["archive_id"], out)
        self.assertIn(row["archive_id"], self.cli("storage"))
        self.assertFalse(self.archive.stat().st_mode & 0o077)
        self.cli("restore", row["archive_id"], "--dry-run")
        self.assertFalse(self.current.exists())
        self.cli("restore", row["archive_id"])
        self.assertTrue(os.path.samestat(original, self.current.stat()))
        self.assertEqual(models.resolve_model_path("mine")[2]["revision"], CURRENT)
        self.assertEqual(library.storage()["retained_bytes"], 0)
        self.fixture.api.assert_not_called()

    def test_default_and_busy_installations_are_protected(self):
        self.install()
        models.set_default("code", "mine")
        with self.assertRaisesRegex(ValueError, "default for code"):
            library.remove("mine")
        self.assertEqual(library.storage()["models"][0]["defaults"], ["code"])
        models.set_default("code", None)
        busy = axiom_resources.ModelSlot(directory=models.LOCAL)
        busy.acquire()
        try:
            with self.assertRaisesRegex(RuntimeError, "busy"):
                library.remove("mine")
            with self.assertRaisesRegex(RuntimeError, "busy"):
                library.update("mine", revision=NEXT)
        finally:
            busy.release()
        self.assertEqual(models.resolve_model_path("mine")[2]["revision"], CURRENT)
        self.assertEqual(list(self.archive.iterdir()), [])

    def test_update_and_exchange_rollback_preserve_defaults_and_verified_copy(self):
        self.install()
        models.set_default("agent", "mine")
        defaults = models.DEFAULTS.read_bytes()
        first = self.current.stat()
        self.assertIn("already", self.cli("update", "mine"))
        self.files[WEIGHT] = tensor()[:-2] + b"\x00\x3c"
        preview = self.cli("update", "mine", "--revision", NEXT, "--dry-run")
        self.assertIn(NEXT, preview)
        self.assertNotIn(WEIGHT, self.fixture.transfers)
        self.assertFalse(self.archive.exists())
        self.assertTrue(os.path.samestat(first, self.current.stat()))
        output = self.cli("update", "mine", "--revision", NEXT)
        self.assertEqual(models.resolve_model_path(capability="agent")[2]["revision"], NEXT)
        retained, = self.archive.iterdir()
        self.assertIn(retained.name, output)
        self.assertTrue(os.path.samestat(first, retained.stat()))
        self.assertEqual((self.current / "snapshot" / WEIGHT).read_bytes(), self.files[WEIGHT])
        self.fixture.api.reset_mock()
        with patch.object(axiom_resources, "unified_memory_gb", return_value=6), \
                self.assertRaisesRegex(ValueError, "budget"):
            library.restore(retained.name)
        self.assertTrue(os.path.samestat(first, retained.stat()))
        library.restore(retained.name)
        self.assertTrue(os.path.samestat(first, self.current.stat()))
        self.assertEqual(models.resolve_model_path("mine")[2]["revision"], CURRENT)
        library.restore(retained.name)
        self.assertEqual(models.resolve_model_path("mine")[2]["revision"], NEXT)
        self.fixture.api.assert_not_called()
        self.assertEqual(models.DEFAULTS.read_bytes(), defaults)

    def test_partial_shard_update_cannot_replace_the_active_model(self):
        self.install()
        self.files["model-00001-of-00002.safetensors"] = self.files.pop(WEIGHT)
        with self.assertRaisesRegex(ValueError, "matching model.safetensors.index.json"):
            library.update("mine", revision=NEXT)
        self.assertEqual(models.resolve_model_path("mine")[2]["revision"], CURRENT)
        self.assertEqual(list(self.archive.iterdir()), [])

    def test_matching_checksums_cannot_publish_invalid_mlx_weights(self):
        for kind in ("text", "vision"):
            with self.subTest(kind=kind):
                if kind == "vision":
                    self.files.update({"preprocessor_config.json": b"{}",
                                       "config.json": b'{"model_type":"qwen2_5_vl","vision_config":{"depth":4}}'})
                manager.install(self.fixture.repo, alias=kind, kind=kind)
                broken = b"\0" * len(tensor())
                with patch.dict(self.files, {WEIGHT: broken}), self.assertRaisesRegex(ValueError, "header"):
                    library.update(kind, revision=NEXT)
                self.assertEqual(models.resolve_model_path(kind)[2]["revision"], CURRENT)
                archive_id = library.update(kind, revision=NEXT)
                retained = self.archive / archive_id
                (retained / "snapshot" / WEIGHT).write_bytes(broken)
                manifest = retained / "install.json"
                entry = json.loads(manifest.read_bytes())
                entry["files"][WEIGHT]["sha256"] = hashlib.sha256(broken).hexdigest()
                manifest.write_text(json.dumps(entry))
                with self.assertRaisesRegex(ValueError, "header"):
                    library.restore(archive_id)
                self.assertEqual(models.resolve_model_path(kind)[2]["revision"], NEXT)

    def test_real_pinned_file_contract_and_legacy_protection(self):
        key = "qwen35-2b"
        dest = models.MODELS_DIR / key
        files = {name: hashlib.sha256(data).hexdigest() for name, data in self.files.items()}
        digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        models.pinned_snapshot(key)
        with patch.object(models, "pinned_snapshot", return_value=(CURRENT, digest)):
            manager.install(key)
            (dest / ".cache").mkdir()
            (dest / ".cache/keep").write_text("private metadata")
            archive_id = library.remove(key)
            library.restore(archive_id)
            self.assertEqual((dest / ".cache/keep").read_text(), "private metadata")
            self.fixture.api.reset_mock()
            for pinned in (key, "flux2-klein-4b-q4"):
                with self.assertRaisesRegex(ValueError, "pinned"):
                    library.update(pinned)
        legacy = models.MODELS_DIR / "qwen35-9b"
        legacy.mkdir()
        for action in (library.remove, library.update):
            with self.assertRaisesRegex(ValueError, "legacy"):
                action("qwen35-9b")
        self.fixture.api.assert_not_called()

    def test_local_import_identity_stays_offline(self):
        original = models.LOCAL / "external-copy"
        original.mkdir()
        for name, data in self.files.items():
            (original / name).write_bytes(data)
        axiom_import.import_model(original, alias="mine")
        with self.assertRaisesRegex(ValueError, "Local imports"):
            library.update("mine")
        archive_id = library.remove("mine")
        self.assertEqual((original / WEIGHT).read_bytes(), tensor())
        library.restore(archive_id)
        self.assertEqual(models.resolve_model_path("mine")[2]["repo"], "local:mine")
        self.fixture.api.assert_not_called()

    def test_untrusted_paths_links_collisions_and_unknown_files(self):
        self.install()
        for archive_id in ("", "../mine", "update-../mine-12345678", "removed-other/in-12345678"):
            with self.assertRaises(ValueError):
                library.restore(archive_id)
        outside = models.LOCAL / "other"
        outside.write_text("untouched")
        note = self.current / "note"
        for link in (os.symlink, os.link):
            link(outside, note)
            with self.assertRaisesRegex(ValueError, "link"):
                library.remove("mine")
            note.unlink()
        note.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            library.remove("mine")
        note.unlink()
        self.archive.symlink_to(models.LOCAL)
        with self.assertRaisesRegex(ValueError, "linked"):
            library.remove("mine")
        self.archive.unlink()
        archive_id = library.remove("mine")
        self.current.mkdir()
        note.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "already exists"):
            library.restore(archive_id)
        self.assertEqual(note.read_bytes(), b"keep")
        self.assertEqual(outside.read_text(), "untouched")
        self.assertTrue((self.archive / archive_id).exists())

    def test_legacy_9b_pin_rejects_mutation_extra_files_and_linked_metadata(self):
        key = "qwen35-9b"
        folder = models.MODELS_DIR / key
        folder.mkdir(parents=True)
        for name, contents in self.files.items():
            (folder / name).write_bytes(contents)
        with self.assertRaisesRegex(ValueError, "pinned files"):
            models.resolve_model_path(key)
        files = {name: hashlib.sha256(data).hexdigest() for name, data in self.files.items()}
        digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        with patch.dict(models._LEGACY_PINS, {key: (CURRENT, digest)}):
            self.assertIn(CURRENT, self.cli("verify", key))
            self.assertEqual(library.storage()["models"][0]["revision"], CURRENT)
            self.assertEqual(next(m["revision"] for m in models.list_models() if m["key"] == key), CURRENT)
            _, _, spec = models.resolve_model_path(key)
            (folder / ".cache").symlink_to(self.current)
            with self.assertRaisesRegex(ValueError, "Linked"):
                models.resolve_model_path(key)
            (folder / ".cache").unlink()
            (folder / "extra.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "pinned files"):
                models.resolve_model_path(key)
            (folder / "extra.json").unlink()
            (folder / WEIGHT).write_bytes(b"x" * len(self.files[WEIGHT]))
            with self.assertRaisesRegex(ValueError, "changed"):
                models.check_snapshot(folder, spec)
            with self.assertRaisesRegex(ValueError, "pinned files"):
                models.resolve_model_path(key)
        self.fixture.api.assert_not_called()

    def test_managed_9b_keeps_install_record_revision(self):
        key = "qwen35-9b"
        manager.install(key, revision=NEXT)
        self.assertIn(NEXT, self.cli("verify", key))
        self.assertEqual(models.resolve_model_path(key)[1], models.LIBRARY / key / "snapshot")

    def test_duplicate_scan_counts_only_matching_bytes_and_skips_links(self):
        folder = models.LIBRARY / ".repair-mine-12345678"
        folder.mkdir(parents=True)
        for name, payload in [("one", b"abc"), ("two", b"abc"), ("three", b"xyz")]:
            (folder / name).write_bytes(payload)
        (models.LIBRARY / "link").symlink_to(folder)
        report = json.loads(self.cli("storage", "--duplicates", "--json"))
        self.assertEqual((report["skipped"], report["total_bytes"], report["duplicate_bytes"]), (1, 9, 3))
        self.assertEqual(report["duplicates"], [
            dict(bytes=3, sha256=hashlib.sha256(b"abc").hexdigest(),
                 paths=[str(folder / "one"), str(folder / "two")])])
        self.assertNotIn("duplicates", json.loads(self.cli("storage", "--json")))
        self.assertEqual((folder / "two").read_bytes(), b"abc")
        self.fixture.api.assert_not_called()

    def test_storage_excludes_links_and_includes_repair_backups(self):
        self.install()
        backup = models.LIBRARY / ".repair-mine-12345678"
        backup.mkdir()
        (backup / "original").write_bytes(b"broken")
        (models.LIBRARY / "link").symlink_to(self.current)
        report = library.storage()
        self.assertEqual(report["skipped"], 1)
        self.assertEqual(report["retained_bytes"], len(b"broken"))
        self.assertCountEqual([row["state"] for row in report["models"]], ["backup", "installed"])
        with patch.object(library, "_MAX_ENTRIES", 1):
            with self.assertRaisesRegex(ValueError, "large"):
                library.remove("mine")
        self.fixture.api.assert_not_called()

    def test_insufficient_disk_memory_and_lost_vision_stop_before_weights(self):
        self.files.update({"preprocessor_config.json": b"{}",
                           "config.json": b'{"model_type":"qwen3_5","vision_config":{"depth":4}}'})
        self.install()
        models.set_default("vision", "mine")
        with patch.object(library.shutil, "disk_usage", return_value=SimpleNamespace(free=1)), \
                self.assertRaisesRegex(ValueError, "disk space"):
            library.update("mine", revision=NEXT)
        self.files["config.json"] = b'{"model_type":"qwen3"}'
        with self.assertRaisesRegex(ValueError, "vision"):
            library.update("mine", revision=NEXT)
        huge = self.fixture.plan(self.fixture.repo, NEXT, kind="text")
        huge["files"][WEIGHT]["size"] = 24 * 1024**3
        huge["size"] = hub.manifest_size(huge["files"])
        self.fixture.api.side_effect = None
        self.fixture.api.return_value = huge
        with self.assertRaisesRegex(ValueError, "12 GiB budget"):
            library.update("mine", revision=NEXT)
        self.assertNotIn(WEIGHT, self.fixture.transfers)
        self.assertEqual(models.resolve_model_path(capability="vision")[2]["revision"], CURRENT)

    def test_image_update_verifies_and_restores_the_selected_variant(self):
        self.files.clear()
        self.files.update(image_files())
        self.install("image")
        with patch.dict(self.files, {UNET: b"corrupt"}), self.assertRaisesRegex(ValueError, "header"):
            library.update("mine", revision=NEXT)
        self.assertEqual(models.resolve_model_path("mine")[2]["revision"], CURRENT)
        archive_id = library.update("mine", revision=NEXT, width=384, height=384)
        self.assertEqual(models.resolve_model_path("mine")[2]["revision"], NEXT)
        library.restore(archive_id)
        self.assertEqual(models.resolve_model_path("mine")[2]["revision"], CURRENT)

    def test_rollback_cannot_break_a_new_vision_default(self):
        self.install()
        self.files.update({"preprocessor_config.json": b"{}",
                           "config.json": b'{"model_type":"qwen3_5","vision_config":{"depth":2}}'})
        archive_id = library.update("mine", revision=NEXT)
        models.set_default("vision", "mine")
        with self.assertRaisesRegex(ValueError, "default for vision"):
            library.restore(archive_id)
        self.assertEqual(models.resolve_model_path(capability="vision")[2]["revision"], NEXT)
        models.set_default("vision", None)
        library.restore(archive_id)
        self.assertEqual(models.resolve_model_path("mine")[2]["revision"], CURRENT)

    def test_failures_concurrent_edit_and_interrupted_exchange_keep_original(self):
        self.install()
        first = self.current.stat()
        with patch.object(recovery, "publish", side_effect=OSError("busy")), self.assertRaises(OSError):
            library.update("mine", revision=NEXT)
        self.assertEqual(list(self.archive.iterdir()), [])
        stage = manager.stage_install
        def concurrent(*args):
            result = stage(*args)
            (self.current / "note").write_text("external")
            return result
        with patch.object(manager, "stage_install", side_effect=concurrent), self.assertRaisesRegex(ValueError, "changed"):
            library.update("mine", revision=NEXT)
        self.assertTrue(os.path.samestat(first, self.current.stat()))
        self.assertEqual((self.current / "note").read_text(), "external")
        (self.current / "note").unlink()
        publish = recovery.publish
        def interrupt(*args, **kwargs):
            publish(*args, **kwargs)
            raise KeyboardInterrupt()
        with patch.object(recovery, "publish", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            library.update("mine", revision=NEXT)
        retained, = self.archive.iterdir()
        self.assertTrue(os.path.samestat(first, retained.stat()))
        self.assertEqual(models.resolve_model_path("mine")[2]["revision"], NEXT)
        (retained / "snapshot" / WEIGHT).write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "size"):
            library.restore(retained.name)
        self.assertEqual(models.resolve_model_path("mine")[2]["revision"], NEXT)


if __name__ == "__main__":
    unittest.main()
