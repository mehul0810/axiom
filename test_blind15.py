"""Integrity checks for the frozen Nano 1.5 evaluation."""
from difflib import SequenceMatcher
import re
import unittest
from unittest.mock import patch

from evals import blind15


def normalized(text):
    return re.sub(r"[^a-z0-9]", "", text.casefold())


class Blind15Tests(unittest.TestCase):
    def test_packet_layout(self):
        rows = blind15.cases()
        self.assertEqual(len(rows), 240)
        self.assertEqual(len(set(blind15.SUITES)), 6)
        self.assertEqual(len({normalized(row["prompt"]) for row in rows}), 240)
        for i, row in enumerate(rows):
            with self.subTest(index=i):
                self.assertEqual(set(row), {"id", "suite", "grade", "prompt", "expected"})
                self.assertEqual(row["id"], f"blind15-{i + 1:03d}")
                self.assertEqual(row["suite"], blind15.SUITES[i // 40])
                self.assertEqual(row["grade"], "exact")
                self.assertTrue(normalized(row["prompt"]))
                self.assertIsInstance(row["expected"], str)
                self.assertRegex(row["expected"], r"^\S+\Z")

    def test_aligned_pairs_and_exact_grading(self):
        rows = blind15.cases()
        for left, right in zip(rows[::2], rows[1::2]):
            with self.subTest(pair=left["id"]):
                self.assertEqual(left["suite"], right["suite"])
                similarity = SequenceMatcher(None, left["prompt"], right["prompt"], autojunk=False)
                self.assertGreaterEqual(similarity.ratio(), 0.8)
                self.assertNotEqual(normalized(left["expected"]), normalized(right["expected"]))
                for row, other in ((left, right), (right, left)):
                    self.assertTrue(blind15.grade(row, row["expected"] + "\n"))
                    self.assertFalse(blind15.grade(row, other["expected"]))
                    self.assertFalse(blind15.grade(row, row["expected"] + "."))

    def test_changed_packet_is_rejected(self):
        with patch.object(blind15, "PACKET") as packet:
            packet.read_bytes.return_value = b"[]"
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                blind15.cases()
