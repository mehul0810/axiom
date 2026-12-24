"""Regression checks for the local planner and its model boundary."""
import unittest
from unittest.mock import Mock

from axiom_plans import solve, first_slot, schedule, threshold, count_progression
from axiom_reasoning import check_calculation
from test_reasoning import QUESTION, token


class PlannerTests(unittest.TestCase):
    def test_supported_operations(self):
        for prompt, value in [
            ("What date is 3 days after March 30, 2027?", "2027-04-02"),
            ("Last Monday of February 2028?", "2028-02-28"),
            ("Busy from 10:00 to 11:00. Earliest 30-minute slot from 08:00?", "08:00"),
            ("When does a 20-minute event start if it ends at 11:00?", "10:40"),
            ("Arrange J, V, Z from left to right. V is before J. Z is before V. "
             "Reply only with the letters without spaces.", "ZVJ"),
            ("X immediately precedes Y. Y before Z. Who is second?", "Y"),
            ("What date is 2 days after 2028-02-28?", "2028-03-01"),
            ("How many weekdays from 2025-01-03 to 2025-01-06 inclusive?", "2"),
            ("A 20-minute event ends at 11:00. When did it start?", "10:40"),
            ("Starts at 23:45. Ends 30 minutes later. Use a 24-hour clock.", "00:15"),
            ("How many minutes elapsed from 23:50 to 00:20?", "30"),
            ("Earliest 15-minute appointment from 08:00? Busy 08:00 to 08:25.", "08:25"),
            ("A takes 5 minutes. B takes 7 minutes. C takes 3 minutes. C needs A and B. Minimum time?", "10"),
            ("R before T. Q after T. Who comes second?", "T"),
            ("5 jobs with 2 retries each. All fail. Total attempts?", "15"),
            ("Plan A costs 10 plus 2 per item. Plan B costs 4 per item. "
             "Minimum count where A is cheaper?", "6"),
        ]:
            with self.subTest(prompt=prompt):
                self.assertEqual(solve(prompt).value, value)

    def test_declines(self):
        for prompt in [
            "A takes 4 minutes. B takes 5 minutes. B needs A. What is the earliest start of B?",
            "X immediately precedes Y. Z before Y. X before Z. Who comes second?",
            "Earliest 15-minute appointment from 08:00? Available 10:00 to 11:00.",
            "A takes 4 minutes. B takes 5 minutes. B needs A. A runs in parallel with B. Minimum time?",
            "What date is 2 days after 2027-01-01 and then 3 days later?",
            "What date is 1 day before 0001-01-01?", "1 day after 2026-02-29?",
            "R before T. Q before T. Who comes second?", "R before T. T before R. Who comes first?",
            "A takes 3 minutes. A needs B. Minimum time?", "2 hours after 26:00?",
            "2 hours after 11:30 PM?", "1.5 hours after 12:00?", "X" * 1025,
        ]:
            with self.subTest(prompt=prompt):
                self.assertIsNone(solve(prompt))

    def test_feasibility(self):
        self.assertEqual(first_slot(0, 10, [(8, 15), (0, 9), (25, 50)]).value, "00:15")
        with self.assertRaises(ValueError):
            first_slot(0, 10, [(0, 9)], 18)
        with self.assertRaises(ValueError):
            schedule({"x": 1, "y": 2}, {"x": ["y"], "y": ["x"]})
        for strict in (False, True):
            self.assertEqual(threshold(12, 2, 0, 5, strict).value, str(4 + strict))
            self.assertEqual(count_progression(0, 12, 3, strict).value, str(4 + strict))

    def test_no_generation_and_minimum_budget(self):
        q = "What date is 1 day after 2028-02-28?"
        self.assertFalse(check_calculation(q, None, self.fail, 127, 512).hint)
        result = check_calculation(q, None, self.fail, 128, 512)
        self.assertIn("2028-02-29", result.hint)
        self.assertEqual(result[1:], (0, 0))

    def test_single_parenthesis_repair(self):
        tok = Mock()
        tok.apply_chat_template.return_value = [1, 2]
        for formula, valid in [("ceil(17/6", True), ("ceil((17/6", False), ("open(2+3", False)]:
            def generate(ids, cap):
                yield token(formula)
            result = check_calculation(QUESTION, tok, generate, 384, 512)
            self.assertEqual("ceil(17/6) = 3" in result.hint, valid)
            self.assertEqual(result.generated_tokens, 7)
