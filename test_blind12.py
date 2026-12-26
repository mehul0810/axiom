"""Check the frozen packet and its grading boundary without running prompt code."""

import json
import re
import unittest
from unittest.mock import patch

from evals import blind12, public_transfer


def _answer(row):
    value = row["expected"]
    return value if row["grade"] == "exact" else json.dumps(value, sort_keys=True)


class Blind12Tests(unittest.TestCase):
    def test_hash_checked_before_parsing_on_every_read(self):
        blind12.cases()
        with patch.object(blind12, "PACKET") as packet:
            packet.read_bytes.return_value = b"{"
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                blind12.cases()

    def test_order_and_shape(self):
        rows = blind12.cases()
        self.assertEqual(len(set(blind12.SUITES)), 8)
        self.assertEqual(len(rows), 128)
        self.assertEqual(len({row["prompt"] for row in rows}), len(rows))
        for i, row in enumerate(rows):
            with self.subTest(index=i):
                self.assertEqual(set(row), {"id", "suite", "prompt", "grade", "expected"})
                self.assertEqual(row["id"], f"blind12-{i + 1:03d}")
                self.assertEqual(row["suite"], blind12.SUITES[i // 16])
                self.assertTrue(row["prompt"].strip())
                self.assertLess(len(row["prompt"]), 1200)
                structured = row["suite"] in {"blind12-json", "blind12-tools"}
                self.assertEqual(row["grade"], "json" if structured else "exact")
                self.assertIsInstance(row["expected"], dict if structured else str)
                self.assertTrue(row["expected"])

    def test_both_directions_of_each_pair(self):
        self.assertIs(blind12.grade, public_transfer.grade)
        rows = blind12.cases()
        for i, row in enumerate(rows):
            with self.subTest(index=i):
                partner = rows[i + 1 if i % 2 == 0 else i - 1]
                self.assertEqual(row["suite"], partner["suite"])
                self.assertTrue(blind12.grade(row, _answer(row)))
                self.assertFalse(blind12.grade(row, _answer(partner)))
                self.assertFalse(blind12.grade(row, "Result: " + _answer(row)))
                if row["suite"] in {"blind12-copy", "blind12-extract"}:
                    self.assertEqual(row["prompt"].count(row["expected"]), 1)
                if row["suite"] == "blind12-function":
                    names = re.findall(r"^def (\w+)\(", row["prompt"], re.MULTILINE)
                    self.assertCountEqual(names, [row["expected"], partner["expected"]])


if __name__ == "__main__":
    unittest.main()
