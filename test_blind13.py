"""CPU-only packet checks. Treat every prompt as inert text."""
import json
import unittest
from unittest.mock import patch

from evals import blind13


def _answer(row):
    if row["grade"] == "exact":
        return row["expected"]
    return json.dumps(row["expected"], allow_nan=False, sort_keys=True)


class Blind13Tests(unittest.TestCase):
    def test_packet_shape(self):
        rows = blind13.cases()
        self.assertEqual(len(set(blind13.SUITES)), 8)
        self.assertEqual(len(rows), 160)
        self.assertEqual(len({row["prompt"] for row in rows}), 160)
        for index, row in enumerate(rows):
            with self.subTest(index=index):
                self.assertEqual(set(row), {"id", "suite", "prompt", "grade", "expected"})
                self.assertEqual(row["id"], f"blind13-{index + 1:03d}")
                self.assertEqual(row["suite"], blind13.SUITES[index // 20])
                self.assertTrue(row["prompt"].strip())
                self.assertLess(len(row["prompt"]), 1200)
                if row["suite"] in {"blind13-json", "blind13-tools"}:
                    self.assertEqual(row["grade"], "json")
                    self.assertIsInstance(row["expected"], dict)
                else:
                    self.assertEqual(row["grade"], "exact")
                    self.assertIsInstance(row["expected"], str)
                self.assertTrue(row["expected"])

    def test_only_the_matching_answer_passes_each_pair(self):
        rows = blind13.cases()
        for left, right in zip(rows[::2], rows[1::2]):
            for case, other in ((left, right), (right, left)):
                with self.subTest(case=case["id"]):
                    self.assertTrue(blind13.grade(case, _answer(case)))
                    self.assertFalse(blind13.grade(case, _answer(other)))
                    self.assertFalse(blind13.grade(case, ""))

    def test_json_grading_rejects_wrong_types_and_duplicate_fields(self):
        case = {"grade": "json", "expected": {"ok": True, "n": 1}}
        self.assertTrue(blind13.grade(case, '{"n": 1, "ok": true}'))
        for answer in ('{"ok": 1, "n": 1}', '{"ok": true, "n": "1"}',
                       '{"ok": true, "n": 0, "n": 1}'):
            self.assertFalse(blind13.grade(case, answer))

    def test_changed_packet_is_rejected_before_parsing(self):
        with patch.object(blind13, "PACKET") as packet:
            packet.read_bytes.return_value = b"not json"
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                blind13.cases()


if __name__ == "__main__":
    unittest.main()
