"""Temporary-only tests for the disposable preprocessing cache."""
from contextlib import closing
from hashlib import sha256
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from model.nano_lab.cache import NanoCache


class NanoCacheTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.parent = Path(temp.name)
        self.cache = NanoCache(self.parent)
        self.db = self.cache.directory / "derived.sqlite3"

    def test_numeric_retention_and_shared_blobs(self):
        c = self.cache
        common = b"shared"
        items = {"blocks": common, "old": b"obsolete" * 65536}
        digests = c.store("2.9", items)
        self.assertEqual(digests["blocks"], sha256(common).hexdigest())
        self.assertEqual(c.store("2.9", items), digests)
        c.store("2.10", {"renamed": common})
        self.assertEqual(c.info()["versions"], ["2.9", "2.10"])
        size = self.db.stat().st_size
        c.store("2.11", {"summary": b"new", "copy": common})
        self.assertEqual(c.info(), dict(versions=["2.10", "2.11"], entries=3, blobs=2, bytes=9))
        self.assertLess(self.db.stat().st_size, size)
        self.assertIsNone(c.get("2.9", "blocks"))
        self.assertEqual(NanoCache(self.parent).get("2.10", "renamed"), common)
        c.store("3.0", {"summary": b"next"})
        self.assertEqual(c.get("2.11", "copy"), common)
        c.store("3.1", {"empty": b""})
        self.assertEqual(c.get("3.1", "empty"), b"")
        self.assertEqual(c.info(), dict(versions=["3.0", "3.1"], entries=2, blobs=2, bytes=4))

    def test_stale_and_conflicting_writes_leave_no_orphans(self):
        c = self.cache
        c.store("2.8", {"stable": b"a"})
        c.store("2.10", {"stable": b"b"})
        c.store("2.8", {"extra": b"c"})
        before = c.info()
        with self.assertRaisesRegex(ValueError, "Stale"):
            c.store("2.9", {"late": b"d"})
        with self.assertRaisesRegex(ValueError, "replace"):
            c.store("2.10", {"trial": b"e", "stable": b"changed"})
        self.assertEqual(c.info(), before)
        self.assertIsNone(c.get("2.10", "trial"))
        self.assertEqual(c.get("2.10", "stable"), b"b")

    def test_invalid_inputs_never_create_storage(self):
        for version in ("2", "v2.1", "2.01", "2.1.1", "-2.1", 2.1):
            with self.assertRaises(ValueError):
                self.cache.store(version, {"key": b"ok"})
        for items in ({}, {"../outside": b"x"}, {"key": 5}, {"huge": bytes(8 * 1024**2 + 1)}):
            with self.assertRaises(ValueError):
                self.cache.store("2.1", items)
        self.assertFalse(self.cache.directory.exists())

    def test_only_explicit_complete_packed_dependencies_survive_rotation(self):
        data = b"one complete array"
        key = "packed-"+sha256(data).hexdigest()+"-0"
        other = "packed-"+sha256(b"another").hexdigest()+"-0"
        items = {key:data,other:b"partial",key[:-1]+"1":data,"index":data}
        self.cache.store("2.6",items)
        self.cache.store("2.7",{"current":b"x"})
        self.cache.store("2.8",{"dep.2.6."+k:v for k,v in items.items()})
        self.assertEqual(self.cache.info()["versions"],["2.7","2.8"])
        self.assertEqual(self.cache.get("2.6",key),data)
        self.assertIsNone(self.cache.get("2.6",other))
        self.assertIsNone(self.cache.get("2.6",key[:-1]+"1"))
        self.assertIsNone(self.cache.get("2.6","index"))
        self.assertIsNone(self.cache.get("2.7",key))
        self.assertEqual(self.cache.info()["blobs"],3)

    def test_reject_corrupt_data_on_read_and_reuse(self):
        self.cache.store("2.4", {"key": b"ok"})
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE blobs SET payload=?", (b"bad",))
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            self.cache.get("2.4", "key")
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            self.cache.store("2.5", {"key": b"ok"})
        self.assertEqual(self.cache.info()["versions"], ["2.4"])

    def test_unrelated_files_directory_and_file_links_are_untouched(self):
        folder = self.parent / "experiment"
        folder.mkdir(mode=0o700)
        source = folder / "weights.safetensors"
        source.write_bytes(b"original")
        source.chmod(0o600)
        root = self.cache.directory
        root.symlink_to(folder)
        with self.assertRaises(ValueError):
            self.cache.store("2.4", {"key": b"data"})
        root.unlink()
        root.mkdir(mode=0o700)
        for link in (os.symlink, os.link):
            link(source, self.db)
            with self.assertRaises(ValueError):
                self.cache.info()
            self.db.unlink()
        (root / "records.json").write_bytes(b"foreign")
        with self.assertRaises(ValueError):
            self.cache.info()
        self.assertFalse(self.db.exists())
        self.assertEqual((root / "records.json").read_bytes(), b"foreign")
        self.assertEqual(source.read_bytes(), b"original")
        self.assertEqual(list(folder.iterdir()), [source])

    def test_foreign_database_and_linked_journal_are_rejected(self):
        self.cache.directory.mkdir(mode=0o700)
        self.db.write_bytes(b"external")
        self.db.chmod(0o600)
        with self.assertRaises(ValueError):
            self.cache.info()
        self.assertEqual(self.db.read_bytes(), b"external")
        self.db.unlink()
        self.cache.store("2.4", {"key": b"safe"})
        journal = self.db.with_name(self.db.name + "-journal")
        journal.symlink_to(self.db)
        with self.assertRaises(ValueError):
            self.cache.store("2.5", {"key": b"new"})
        self.assertTrue(journal.is_symlink())
        journal.unlink()
        self.assertEqual(self.cache.get("2.4", "key"), b"safe")

    def test_unrecognized_journal_is_preserved(self):
        self.cache.store("2.4", {"key": b"safe"})
        journal = self.db.with_name(self.db.name + "-journal")
        for data in (b"other records", bytes(8) + b"other records", bytes(512)):
            journal.write_bytes(data)
            journal.chmod(0o600)
            with self.assertRaisesRegex(ValueError, "journal"):
                self.cache.store("2.5", {"key": b"new"})
            self.assertEqual(journal.read_bytes(), data)

    def test_failed_creation_can_retry(self):
        with patch("model.nano_lab.cache._initialize", side_effect=OSError("no space")):
            with self.assertRaisesRegex(OSError, "no space"):
                self.cache.store("2.4", {"key": b"safe"})
        self.assertFalse(self.db.exists())
        self.cache.store("2.4", {"key": b"safe"})
        self.assertEqual(self.cache.get("2.4", "key"), b"safe")

    def test_redirected_parent_cannot_create_a_cache_elsewhere(self):
        parent = self.parent / "parent"
        outside = self.parent / "outside"
        parent.mkdir()
        outside.mkdir()
        cache = NanoCache(parent)
        parent.rmdir()
        parent.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "parent"):
            cache.store("2.4", {"key": b"data"})
        self.assertEqual(list(outside.iterdir()), [])

    def _child(self, script, *args):
        return subprocess.Popen([sys.executable, "-B", "-c", script, str(self.parent), *args],
                                cwd=Path(__file__).resolve().parent)

    def test_concurrent_writers_keep_all_references(self):
        script = """
import sys
from model.nano_lab.cache import NanoCache
NanoCache(sys.argv[1]).store('2.10', {sys.argv[2]: b'shared'})
"""
        writers = [self._child(script, str(i)) for i in range(5)]
        self.assertEqual([p.wait(timeout=20) for p in writers], [0] * 5)
        self.assertEqual(self.cache.info(), dict(versions=["2.10"], entries=5, blobs=1, bytes=6))

    def test_process_death_before_commit_recovers_previous_contents(self):
        self.cache.store("2.9", {"full": b"original" * 65536})
        before = self.cache.info()
        script = """
import os, sys
from model.nano_lab.cache import NanoCache
with NanoCache(sys.argv[1])._open() as db:
    db.execute('PRAGMA cache_size=2')
    db.execute('BEGIN IMMEDIATE')
    db.execute('DELETE FROM entries')
    db.execute('DELETE FROM blobs')
    os._exit(17)
"""
        self.assertEqual(self._child(script).wait(timeout=20), 17)
        self.assertEqual(self.cache.info(), before)
        self.assertEqual(self.cache.get("2.9", "full"), b"original" * 65536)


if __name__ == "__main__":
    unittest.main()
