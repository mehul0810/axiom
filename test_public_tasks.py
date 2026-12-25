"""Offline checks for the public, non-executing benchmark subsets."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evals import public_tasks as tasks


class PublicTasksTests(unittest.TestCase):
    def test_ifeval_constraint_only(self):
        for rule, params, good, bad in (
            ("startend:quotation", {}, '"hello"', '"hello" extra'),
            ("detectable_format:number_bullet_lists", {"num_bullets": 3},
             "* A\n- B\n* C", "* A\n**bold**\n* C"),
            ("keywords:frequency", {"keyword": "test", "frequency": 3, "relation": "at least"},
             "Test test TEST test", "test test"),
        ):
            case = dict(suite="ifeval", rule=rule, params=params)
            self.assertTrue(tasks.grade(case, good))
            self.assertFalse(tasks.grade(case, bad))
            self.assertFalse(tasks.grade(case, " "))

    def test_bfcl_exact_structure_without_execution(self):
        case = dict(suite="bfcl", function="demo.add", params={"x": [2], "y": [3]})
        self.assertTrue(tasks.grade(case, "demo.add(y = 3, x=2)"))
        for bad in ("demo.add(x=2)", "demo.add(2,3)", "demo.add(x=2,x=2,y=3)",
                    "demo.add(x=3,y=2)", "demo.add(x=2,y=3,z=4)", "demo.add(x=2,y=3); exit()",
                    "demo.add(x=2,y=int(3))", "demo.add(x=2,y=3) # ignored", "demoXadd(x=2,y=3)"):
            self.assertFalse(tasks.grade(case, bad), bad)

    def test_gsm8k_exact_integer(self):
        case = dict(suite="gsm8k", expected="4")
        self.assertTrue(tasks.grade(case, "4\n"))
        for bad in ("", "4.0", "4 dollars", "14", "3 or 4"):
            self.assertFalse(tasks.grade(case, bad))

    def test_verify_download_and_deny_cache_replacement(self):
        data = b'{"key":1}\n'
        sources = {"fixture": ("example", sha256(data).hexdigest())}
        with TemporaryDirectory() as tmp, patch.object(tasks, "_SOURCES", sources), \
                patch.object(tasks, "urlopen") as download:
            cache = Path(tmp)
            path = cache / "fixture"
            download.return_value = BytesIO(b"invalid")
            with self.assertRaises(ValueError):
                tasks.prepare(cache)
            self.assertFalse(path.exists())
            download.return_value = BytesIO(data)
            tasks.prepare(cache)
            tasks.prepare(cache)
            self.assertEqual(tasks._rows(cache, "fixture"), [{"key": 1}])
            path.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                tasks.prepare(cache)
            with self.assertRaises(ValueError):
                tasks._rows(cache, "fixture")
            self.assertEqual(path.read_bytes(), b"modified")
            self.assertEqual(download.call_count, 2)
