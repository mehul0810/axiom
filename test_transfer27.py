"""Check the sealed paired-reading fixture without running a model."""

from collections import defaultdict
from pathlib import Path
import re
import runpy
import unittest

_SOURCE = Path(__file__).resolve().parent / "evals" / "transfer27.py"
cases = runpy.run_path(str(_SOURCE))["cases"]


class Transfer27Test(unittest.TestCase):
    def setUp(self):
        self.rows = cases()

    def test_schema_and_identity(self):
        labels = dict(section="language", task="language", suite="instruction", form="literal")
        self.assertEqual(len(self.rows), 120)
        self.assertEqual(len({row["id"] for row in self.rows}), 120)
        self.assertEqual(len({row["prompt"] for row in self.rows}), 120)
        for row in self.rows:
            self.assertEqual(set(row), set(labels) | {"id", "pair", "prompt", "expected"})
            self.assertEqual({key: row[key] for key in labels}, labels)
            self.assertTrue(row["id"].startswith("transfer27-"))
            self.assertTrue(all(isinstance(v, str) and v.strip() == v and v for v in row.values()))

    def test_pair_structure(self):
        pairs = defaultdict(list)
        for row in self.rows:
            pairs[row["pair"]].append(row)
        self.assertEqual(len(pairs), 60)
        passages = set()
        for pair, rows in pairs.items():
            with self.subTest(pair=pair):
                self.assertEqual(len(rows), 2)
                left, right = (row["prompt"].split("\n\n") for row in rows)
                self.assertEqual(left[:2], right[:2])
                self.assertNotEqual(left[2], right[2])
                self.assertNotEqual(rows[0]["expected"].casefold(), rows[1]["expected"].casefold())
                passages.add(left[1])
        self.assertEqual(len(passages), 60)

    def test_instructions_and_question(self):
        for row in self.rows:
            with self.subTest(case=row["id"]):
                instructions, passage, question = row["prompt"].split("\n\n")
                self.assertIn("Copy only", instructions)
                self.assertIn("exactly as it appears in the passage", instructions)
                self.assertIn("reply only with unknown", instructions)
                self.assertTrue(passage.strip())
                self.assertNotIn("?", passage)
                self.assertEqual(question.count("?"), 1)
                self.assertRegex(question, r"\? (Copy|Give) .+\.$")

    def test_literal_spans_and_extent(self):
        for row in self.rows:
            with self.subTest(case=row["id"]):
                _, passage, question = row["prompt"].split("\n\n")
                answer = row["expected"]
                if answer == "unknown":
                    continue
                self.assertRegex(passage, r"(?<!\w)" + re.escape(answer) + r"(?!\w)")
                instruction = question.split("? ")[1]
                width = 3 if "three-word" in instruction else 2 if "two-word" in instruction else 1
                self.assertEqual(len(answer.split()), width)

    def test_missing_information(self):
        missing = [row for row in self.rows if row["expected"] == "unknown"]
        self.assertEqual(len(missing), 12)
        self.assertEqual(len({row["pair"] for row in missing}), 12)
        self.assertTrue(all("unknown" not in row["prompt"].split("\n\n")[1].lower()
                            for row in self.rows))

    def test_reproducible_and_independent(self):
        self.assertEqual(cases(), self.rows)
        self.rows[0]["expected"] = ""
        self.assertTrue(cases()[0]["expected"])


if __name__ == "__main__":
    unittest.main()
