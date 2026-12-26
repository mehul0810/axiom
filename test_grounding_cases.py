import ast
from collections import Counter
import json
import re
import unittest
from unittest.mock import patch

from evals import grounding_cases as packet
from evals.public_transfer import grade


class GroundingCasesTests(unittest.TestCase):
    def test_frozen_order_and_pairing(self):
        rows = packet.cases()
        suites = ("copy", "retrieval", "json", "tool")
        self.assertEqual([r["id"] for r in rows], [
            f"{suite}-{number:02}{side}"
            for suite in suites for number in range(1, 21) for side in "ab"
        ])
        self.assertEqual(Counter(r["suite"] for r in rows), dict.fromkeys(suites, 40))
        self.assertEqual(len({r["prompt"] for r in rows}), 160)
        for row in rows:
            self.assertEqual(row["id"].rsplit("-", 1)[0], row["suite"])
            exact = row["suite"] in ("copy", "retrieval")
            self.assertEqual(row["grade"], "exact" if exact else "json")
        with patch.object(packet, "PACKET") as altered:
            altered.read_bytes.return_value = b"[]"
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                packet.cases()

    def test_existing_grader_accepts_reference_and_rejects_counterfactual(self):
        self.assertIs(packet.grade, grade)
        rows = packet.cases()
        for i, row in enumerate(rows):
            with self.subTest(case=row["id"]):
                answer = row["expected"]
                if row["grade"] == "json":
                    answer = json.dumps(answer, sort_keys=True, allow_nan=False)
                self.assertTrue(grade(row, answer))
                self.assertFalse(grade(rows[i ^ 1], answer))
                self.assertFalse(grade(row, answer + " (done)"))

    def test_copy_and_retrieval_are_grounded(self):
        snippets, targets = set(), set()
        for row in packet.cases():
            if row["suite"] == "copy":
                self.assertEqual(row["prompt"].count(row["expected"]), 1, row["id"])
            if row["suite"] != "retrieval":
                continue
            blocks = re.findall(r"^def .+\n(?: +.+(?:\n|$))+", row["prompt"], re.M)
            names = [ast.parse(block).body[0].name for block in blocks]
            self.assertEqual(len(set(names)), 3, row["id"])
            self.assertEqual(names.count(row["expected"]), 1, row["id"])
            snippets.update(block.rstrip() for block in blocks)
            targets.add(row["expected"])
        self.assertEqual(len(snippets), 48)
        self.assertEqual(len(targets), 40)

    def test_structured_answers_require_exact_keys_and_types(self):
        for row in packet.cases():
            if row["grade"] != "json":
                continue
            expected = row["expected"]
            with self.subTest(case=row["id"]):
                self.assertFalse(grade(row, json.dumps(json.dumps(expected))))
                if row["suite"] == "tool":
                    self.assertIsInstance(expected, dict)
                    for key in expected:
                        self.assertIn(key, row["prompt"])
                    self.assertFalse(grade(row, json.dumps(dict(expected, extra=None))))
                if isinstance(expected, dict):
                    key, value = next(iter(expected.items()))
                    duplicate = json.dumps({key: value})[:-1] + "," + json.dumps(expected)[1:]
                    self.assertFalse(grade(row, duplicate))
                    for key, value in expected.items():
                        if isinstance(value, int):
                            wrong = int(value) if isinstance(value, bool) else float(value)
                            self.assertFalse(grade(row, json.dumps({**expected, key: wrong})))
