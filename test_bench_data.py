"""Offline benchmark adapter checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evals import bench_data as data


class BenchmarkDataTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name)

    def test_exports(self):
        rows = {
            "livecodebench": dict(question_id="a", question_content="Example", starter_code="def f():"),
            "ruler": dict(index=1, input="Example", answer_prefix=" Answer:"),
            "mmlu_pro": dict(question_id=2, question="Example", options=["one", "two"], answer="B"),
        }
        with patch.object(data, "CACHE", self.cache):
            for suite, row in rows.items():
                path = self.cache / (suite + ".jsonl")
                line = json.dumps(dict(row, private_test_cases="SECRET", outputs=["SECRET"])) + "\n"
                path.write_text(line)
                item, = data.cases(suite)
                self.assertNotIn("SECRET", item["prompt"])
                self.assertIsInstance(item["id"], str)
                if suite == "mmlu_pro":
                    self.assertEqual(item["target"], "B")
                    self.assertIn("B. two", item["prompt"])
                elif suite == "ruler":
                    self.assertEqual(item["prompt"], "Example Answer:")
                else:
                    self.assertIn("def f():", item["prompt"])
                for bad in ("", line + line, "{}"):
                    path.write_text(bad)
                    with self.assertRaises(ValueError):
                        data.cases(suite)

    def test_reject_unverified_sources(self):
        with patch.object(data, "CACHE", self.cache):
            (self.cache / "test.jsonl").write_text("{}")
            for suite in ("gsm8k", "../test", "ruler", "polyglot"):
                with self.assertRaises(ValueError):
                    data.cases(suite)

    @unittest.skipUnless((data.CACHE / "polyglot.zip").is_file(), "requires prepared public cache")
    def test_full_cache(self):
        counts = dict(gsm8k=1319, ifeval=541, bfcl=400, humanevalplus=164, mbppplus=378, polyglot=225)
        for suite, count in counts.items():
            rows = data.cases(suite)
            self.assertEqual(len(rows), count)
            self.assertEqual(rows, data.cases(suite))
            if suite == "polyglot":
                self.assertEqual(len({row["id"].split("/")[0] for row in rows}), 6)
            if suite == "gsm8k":
                self.assertEqual(rows[0]["target"], "18")
