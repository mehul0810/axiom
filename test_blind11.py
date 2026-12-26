"""Regression checks for packet integrity and scoring. No model or code execution."""
import json
import unittest
from collections import Counter
from unittest.mock import patch

from evals import blind11, public_transfer


class Blind11Test(unittest.TestCase):
    def test_frozen_inventory(self):
        rows = blind11.cases()
        self.assertEqual(len(rows), 480)
        self.assertEqual(Counter(r["suite"] for r in rows), dict.fromkeys(blind11.SUITES, 60))
        self.assertEqual(len({r["prompt"].strip().casefold() for r in rows}), 480)
        self.assertEqual(len({r["id"] for r in rows}), 480)
        self.assertIs(blind11.grade, public_transfer.grade)

    def test_modified_packet_rejected(self):
        data = blind11.PACKET.read_bytes()
        with patch.object(blind11, "PACKET") as packet:
            packet.read_bytes.return_value = data + b" "
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                blind11.cases()

    def test_grading(self):
        for row in blind11.cases():
            with self.subTest(case_id=row["id"]):
                structured = row["suite"] == "nano-json"
                self.assertEqual(row["grade"], "json" if structured else "exact")
                answer = row["expected"]
                if structured:
                    answer = json.dumps(answer, sort_keys=True, allow_nan=False)
                self.assertTrue(answer.strip() and row["prompt"].strip())
                self.assertTrue(blind11.grade(row, " " + answer + "\n"))
                for wrong in ("", "null", answer + " extra", '{"x":1,"x":2}'):
                    self.assertFalse(blind11.grade(row, wrong))


if __name__ == "__main__":
    unittest.main()
