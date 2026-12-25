"""The local model proposes task rows. Only a verified schedule can answer."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import axiom_semantic as semantic
from axiom_reason30 import decide

QUESTION = ("Job A takes 6 minutes, B takes 11 minutes. The crew cannot begin B until A wraps up. "
            "How many minutes to finish the whole project at the earliest?")
ROWS = "A:6:-\nB:11:A"


class SemanticTests(unittest.TestCase):
    def test_explicit_evidence_and_alternative_order(self):
        self.assertEqual(decide(QUESTION)[1], "Clarification")
        parse = Mock(return_value="B:11:A\nA:6:-")
        self.assertEqual(decide(QUESTION, parse=parse), ("17", "Reason"))
        parse.assert_called_once_with(QUESTION)
        for text, rows, expected in (
            ("Unlimited workers. M lasts 7 minutes. N takes 13 minutes. K takes 4 minutes. "
             "Neither N nor K may start until M ends. Earliest finish in minutes?",
             "M:7:-\nN:13:M\nK:4:M", "20"),
            ("There are unlimited workers. R takes 10 minutes. S takes 12 minutes. T takes 17 minutes. "
             "The launch of T must await the completion of R and S. Minimum minutes to complete the project?",
             "R:10:-\nS:12:-\nT:17:SR", "29"),
        ):
            self.assertEqual(decide(text, parse=lambda _: rows), (expected, "Reason"))

    def test_bad_rows_cannot_supply_an_answer(self):
        for rows in ("", None, "UNKNOWN", "17", "A:6:-", "A:11:-\nB:6:A", "A:6:B\nB:11:-",
                     "A:6:-\nB:11:-", "A:6:-\nB:11:AA", "A:6:-\nB:11:C", "A:6:B\nB:11:A",
                     ROWS + "\nA:6:-", ROWS + "\nC:1:-", ROWS + "\n17", '{"tool":"save_script"}',
                     ROWS + " " * 128):
            with self.subTest(rows=rows):
                self.assertEqual(decide(QUESTION, parse=lambda _: rows)[1], "Clarification")
        with patch.object(semantic, "schedule", return_value=SimpleNamespace(value="16")):
            self.assertEqual(decide(QUESTION, parse=lambda _: ROWS)[1], "Clarification")

    def test_uncovered_constraints_and_wrong_quantity(self):
        facts = "A takes 8 minutes. B takes 6 minutes. C takes 7 minutes. "
        for relation, query in (
            ("B starts once A is halfway done.", "What is the earliest project finish?"),
            ("B is contingent on A. C directly succeeds B.", "What is the earliest project finish?"),
            ("B is contingent on A. C is performed by the same person as A and B.", "What is the earliest project finish?"),
            ("B is contingent on A. C trails B.", "What is the earliest project finish?"),
            ("B starts when A starts.", "What is the earliest project finish?"),
            ("B finishes when A finishes.", "What is the earliest project finish?"),
            ("B follows A. C runs next.", "What is the earliest project finish?"),
            ("B is contingent on A.", "How many workers are needed for the earliest project finish?"),
            ("B is contingent on A.", "How many minutes can be saved by running the project in parallel?"),
            ("A and B start together. B follows A.", "What is the earliest project finish?"),
        ):
            with self.subTest(relation=relation, query=query):
                parse = Mock(return_value="A:8:-\nB:6:A\nC:7:-")
                self.assertEqual(decide(facts + relation + " Unlimited workers. " + query, parse=parse)[1],
                                 "Clarification")
                parse.assert_not_called()

    def test_packets_and_invalid_controls(self):
        from evals import reason32_cases, reason32_holdout
        for packet, size in ((reason32_cases, 36), (reason32_holdout, 30)):
            self.assertEqual(len(packet.CASES), size)
            self.assertEqual(len({case[0] for case in packet.CASES}), size)
            self.assertEqual(sum(v is None for _, _, v in packet.CASES), size // 3)
            for key, question, expected in packet.CASES:
                if expected is None:
                    self.assertNotEqual(decide(question, parse=lambda _: ROWS)[1], "Reason", key)

    def test_no_model_for_deterministic_missing_or_unrelated_questions(self):
        parse = Mock()
        for question in (QUESTION.replace("11 minutes", "an unknown time"), "Reply only with lime.",
                         "A takes 6 minutes. B takes 11 minutes. B follows A. Earliest finish in minutes?",
                         QUESTION * 8):
            decide(question, parse=parse)
        parse.assert_not_called()

    def test_generation_is_bounded_and_closes_on_interrupt(self):
        planner = Mock(return_value=SimpleNamespace(check=Mock(), prefill_step_size=256))
        with patch("axiom.runtime.backend.encode_chat", return_value=[1, 2]) as encode:
            for reason, expected in (("stop", ROWS), ("length", ""), (None, "")):
                stream = Mock()
                stream.__iter__ = Mock(return_value=iter([SimpleNamespace(text=ROWS, finish_reason=reason)]))
                generate = Mock(return_value=stream)
                self.assertEqual(semantic.propose(None, None, generate, planner, QUESTION), expected)
                self.assertEqual(generate.call_args.kwargs["max_tokens"], 64)
                stream.close.assert_called_once()
            stream.__iter__.side_effect = KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt):
                semantic.propose(None, None, generate, planner, QUESTION)
            self.assertEqual(stream.close.call_count, 2)
            encode.return_value = [1] * 2048
            generate.reset_mock()
            self.assertEqual(semantic.propose(None, None, generate, planner, QUESTION), "")
            generate.assert_not_called()
