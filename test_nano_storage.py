"""Nano checkpoint indexing and capacity checks on temporary fixtures."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from model.nano_lab import storage
from model.nano_lab.cache import NanoCache


class InventoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        parent = Path(tmp.name).resolve()
        self.cache = NanoCache(parent)
        self.root = parent / "nano"
        self.root.mkdir()
        self.model = self.root / "a.safetensors"
        self.model.write_bytes(b"weights")
        self.sha = storage.digest(self.model)

    def test_index_and_reuse_preserve_distinct_paths(self):
        copy = self.root / "b.safetensors"
        copy.write_bytes(b"weights")
        (self.root / "evidence").write_bytes(b"keep")
        index = storage.inventory(self.root)
        self.assertEqual(index["logical_bytes"], 18)
        self.assertEqual(index["checkpoint_paths"], 2)
        self.assertEqual(index["checkpoint_bytes"], 14)
        self.assertEqual(index["distinct_checkpoint_bytes"], 7)
        with self.assertRaises(ValueError):
            storage.reference(self.cache, "2.4", index, ["missing"])
        for v in ("2.4", "2.5", "2.6"):
            storage.reference(self.cache, v, index, [self.model.name, copy.name], self.root)
            self.assertEqual(storage.locate(self.cache, v, self.sha, self.root), self.model)
        self.assertEqual(self.cache.info()["blobs"], 1)
        self.assertIsNone(storage.locate(self.cache, "2.4", self.sha, self.root))
        self.assertEqual(storage.inventory(self.root)["checkpoints"], index["checkpoints"])
        self.model.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed"):
            storage.locate(self.cache, "2.6", self.sha, self.root)

    def test_stale_index_cannot_expire_previous_references(self):
        index = storage.inventory(self.root)
        for version in ("2.4", "2.5"):
            storage.reference(self.cache, version, index, [self.model.name], self.root)
        self.model.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed"):
            storage.reference(self.cache, "2.6", index, [self.model.name], self.root)
        self.assertEqual(self.cache.info()["versions"], ["2.4", "2.5"])

    def test_changed_tree_invalidates_inventory(self):
        def change(path):
            (self.root / "other").touch()
            return self.sha
        with patch.object(storage, "digest", change), self.assertRaisesRegex(ValueError, "changed"):
            storage.inventory(self.root)

    def test_reject_links_and_escaping_references(self):
        link = self.root / "link.safetensors"
        link.symlink_to(self.model)
        with self.assertRaises(ValueError):
            storage.inventory(self.root)
        for i, raw in enumerate((b'["../a.safetensors"]', b'["link.safetensors"]', b'[]')):
            v = f"3.{i}"
            self.cache.store(v, {self.sha: raw})
            with self.assertRaises(ValueError):
                storage.locate(self.cache, v, self.sha, self.root)

    def test_peak_allocation_leaves_reserve(self):
        with patch.object(storage.shutil, "disk_usage") as usage:
            usage.return_value.free = 11
            self.assertEqual(storage.require_space(self.root, 6, reserve=5), 11)
            with self.assertRaises(OSError):
                storage.require_space(self.root, 7, reserve=5)
            for value in (-1, 1.5, False):
                with self.assertRaises(ValueError):
                    storage.require_space(self.root, value)
