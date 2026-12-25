"""Behavior at the boundary between symbolic plans, model templates and visible replies."""
from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import Mock, patch

import axiom_chat as chat
from axiom_constraints import Constraint, unique_order
from axiom_plans import solve
from axiom_reasoning import VisibleAnswer, check_calculation, choose_thinking
from evals import workflows
from evals.workflow_cases import Case
from test_reasoning import token


class Operations(unittest.TestCase):
    def test_elapsed_and_rollover(self):
        for start, end, qualifier, minutes in [
            ("10:00", "11:00", "the next day", 1500),
            ("23:59", "00:01", "tomorrow", 2),
            ("08:15", "08:15", "the following day", 1440),
            ("21:00", "23:00", "the same day", 120),
        ]:
            self.assertEqual(solve(f"How many minutes elapsed from {start} to {end} {qualifier}?").value,
                             str(minutes))
        self.assertIsNone(solve("How many minutes elapsed from 22:00 to 02:00 the same day?"))

    def test_operations(self):
        for question, result in [
            ("What date is 9 days after 25 February 2024?", "2024-03-05"),
            ("What time was it 4 hours and 19 minutes ago at 02:03?", "21:44"),
            ("What weekday is 1 week after 2027-02-15?", "Monday"),
            ("Between 08:00 and 10:00 I am busy 08:20 to 09:00, 08:45 to 09:30. "
             "How many minutes in total are free?", "50"),
            ("A starts with 20 coins and earns 3 per day. Fewest days to exceed 26?", "3"),
            ("How many integers from 9 through 24 inclusive are divisible by 4?", "4"),
            ("Play X, Y, Z. X is second. Z immediately follows X. Reply with the letters in order.", "YXZ"),
            ("Cards list (size, value) as R(1,8), T(3,8), G(4,5). Keep size at least 2. "
             "Sort by value descending, then size ascending. Reply with the letters.", "TG"),
            ("Start with 1,2,9. Add 2 to each number, then reverse the list. Reply with comma-separated digits.", "11,4,3"),
            ("Start with QWER. Move the first letter to the end. Reverse the string. Reply with the result.", "QREW"),
        ]:
            with self.subTest(question=question):
                self.assertEqual(solve(question).value, result)

    def test_declines_unsupported_steps_and_large_searches(self):
        for question in [
            "A is before B. B is first. Who is first?",
            "Start with QWER. Delete the second letter. Rotate twice. Reply with the result.",
            "Start with AB. Swap the second and fifth letters. Give the result.",
            "Play A, B, C. B is first. A is first. Reply with the letters in order.",
            "Play A, B, C. B is first. Reply with the letters in order.",
            "Play A, B, C. B is first. B before A. A before C. Give the letters in reverse order.",
        ]:
            with self.subTest(question=question):
                self.assertIsNone(solve(question))
        self.assertIsNone(unique_order("ABCDEFGH", [Constraint("A", "before", "B")]))

    def test_generated_graph_requires_source_quantities_and_known_nodes(self):
        question = "Pack takes 3 minutes. Ship takes 5 minutes. Ship depends on Pack. Minimum time?"
        # Exercise the model fallback independently of the deterministic parser.
        tok = Mock()
        tok.apply_chat_template.return_value = [1, 2]
        for graph, valid in [
            ("Pack:3;Ship:5>Pack", True), ("Pack:5;Ship:3>Pack", False),
            ("Pack:3;Ship:5>Lost", False), ("Pack:3>Ship;Ship:5>Pack", False),
            ("Pack:3;Ship:5>Pack;print(123)", False), ("Pack:3;Ship:50>Pack", False),
        ]:
            def generate(ids, cap):
                yield token(graph)
            with patch("axiom_reasoning.solve", return_value=None):
                result = check_calculation(question, tok, generate, 384, 512)
            self.assertEqual("8 minutes" in result.hint, valid)
            self.assertEqual(result.generated_tokens, 7)
            self.assertNotIn(graph, result.hint)


class ThinkingTests(unittest.TestCase):
    def test_whole_words(self):
        for text in ("Change the border color to blue.", "List independent films.", "My preorder arrived."):
            self.assertFalse(choose_thinking(text, "auto"))
        for text in ("Does Y depend on X?", "A before C", "Schedule a meeting", "Explain dependencies"):
            self.assertTrue(choose_thinking(text, "auto"))

    def test_chat_and_eval_keep_local_check_and_hide_template_prefix(self):
        tok = Mock()
        tok.apply_chat_template.return_value = [1, 2]
        tok.decode.return_value = "assistant\n<think>\n"
        question = "What date is three days after 2028-02-27?"
        calls = []

        def generate(*args, **opts):
            calls.append(opts["max_tokens"])
            yield token("private</thi", 2, None)
            yield token("nk>2028-03-01", 6)
        out = io.StringIO()
        with patch.object(chat, "make_repetition_processors", return_value=None), redirect_stdout(out):
            answer = chat._stream_reply(None, tok, generate, [], question, 384, "", None, None,
                                        route=True, thinking_mode="auto")
        self.assertNotIn("private", out.getvalue())
        self.assertEqual(answer[0], "2028-03-01")
        self.assertIn("Local calculation", tok.apply_chat_template.call_args.args[0][0]["content"])
        self.assertTrue(tok.apply_chat_template.call_args.kwargs["enable_thinking"])
        row = {}
        case = Case("sample", "reasoning", question, "hidden-key")
        with patch.object(workflows, "make_repetition_processors", return_value=None):
            result = workflows.infer(case, row, None, tok, generate, Mock(), 384, 4096, 128,
                                     assisted=True, thinking="auto")
        self.assertTrue(row["thinking"])
        self.assertEqual(result, answer[0])
        self.assertEqual(calls, [384, 384])
        self.assertEqual(row["generated_tokens"], 6)
        self.assertNotIn("hidden-key", str(tok.apply_chat_template.call_args_list))
        self.assertIn("Local calculation", tok.apply_chat_template.call_args.args[0][0]["content"])
        self.assertTrue(tok.apply_chat_template.call_args.kwargs["enable_thinking"])

    def test_hidden_stream_boundary(self):
        tok = Mock()
        tok.decode.return_value = "assistant"
        visible = VisibleAnswer(tok, [1], True)
        self.assertEqual(visible.feed("<thi"), "")
        self.assertEqual(visible.feed("nk>hidden"), "")
        with self.assertRaisesRegex(ValueError, "without an answer"):
            visible.finish()
        self.assertEqual(visible.feed("</think>done"), "done")
        self.assertEqual(visible.finish(), "")

    def test_templates_without_opening_tag_are_unchanged(self):
        tok = Mock()
        tok.decode.return_value = "assistant\n"
        self.assertEqual(VisibleAnswer(tok, [1], True).feed("Hello"), "Hello")


class VerificationTests(unittest.TestCase):
    def test_day_number_recurrence_and_work_week(self):
        for q, value in [
            ("2027-01-01 is day 1. What date is day 60?", "2027-03-01"),
            ("Every 12 days starting on 2026-12-30. First event date in 2027?", "2027-01-11"),
            ("What date is 2 working days after 2027-01-01?", "2027-01-05"),
            ("What date is 1 business day before 2027-01-04?", "2027-01-01"),
            ("What is the minimum number of rows in a square grid with equal rows and columns "
             "to seat 10 people, one per cell?", "4"),
            ("At 09:00 UTC+01:00 what is local time in UTC-04:00?", "04:00"),
            ("Sessions run 08:00 to 11:00. Each takes 40 minutes with a 10 minute gap "
             "between sessions only. Maximum sessions?", "3"),
            ("Starts at 11:30. Runs for 75 minutes at normal speed. Finish at 1.5 times normal speed?", "12:20"),
            ("From 11:45 AM every 15 minutes until 12:30 PM inclusive. How many?", "4"),
        ]:
            with self.subTest(q=q):
                self.assertEqual(solve(q).value, value)

    def test_graph_rejects_fabricated_edge(self):
        from axiom_reasoning import _graph_hint
        self.assertFalse(_graph_hint("A takes 4 minutes. B takes 5 minutes. Both run in parallel.", "A:4;B:5>A"))

    def test_reservation_is_per_request(self):
        from axiom.runtime.backend import reserve_answer_tokens
        tokenizer = Mock()
        tokenizer.decode.return_value = "assistant<think>"
        tokenizer.encode.return_value = [12]
        original = [object()]
        a = reserve_answer_tokens(original, tokenizer, [1], 8)
        b = reserve_answer_tokens(original, tokenizer, [1], 8)
        self.assertIsNot(a[-1], b[-1])
        self.assertEqual(len(original), 1)
        for _ in range(4):
            self.assertEqual(a[-1]([], "untouched"), "untouched")
        tokenizer.decode.return_value = "assistant"
        self.assertIs(reserve_answer_tokens(original, tokenizer, [1], 8), original)

    def test_parallel_minutes_keep_source_numbers(self):
        from axiom_reasoning import _clock_schedule, _duration_hint
        question = "At 22:50 tasks take 40 and 60 minutes in parallel, then 18 minutes. Earliest finish?"
        anchor = _clock_schedule(question)
        self.assertIn("00:08", _duration_hint(anchor, "max(40,60)+18"))
        for invalid in ("40+60+18", "max(40,60)+17", "max(40,60)+18;print()", "max(40,60)"):
            self.assertFalse(_duration_hint(anchor, invalid))

    def test_clock_boundaries_and_overlaps(self):
        for text, expected in [
            ("At 20:15 when is halfway between 20:15 and 23:15?", None),
            ("When is halfway between 20:00 and 01:00 next day?", "22:30"),
            ("How many distinct minutes are busy 12:00 to 12:15 and 12:08 to 12:25?", "25"),
            ("Trains leave every 11 minutes starting at 09:05. First at or after 09:40?", "09:49"),
            ("From 10:00 to 14:00 how many minutes working if breaks total 34 minutes?", "206"),
            ("Starting together at 05:00, bells ring every 12 minutes and every 18 minutes. "
             "When do they next coincide?", "05:36"),
            ("A 9-day trip starts on 2028-02-26. Counting that as day one, when is the last day?", "2028-03-05"),
        ]:
            with self.subTest(text=text):
                result = solve(text)
                self.assertEqual(result.value if result else None, expected)


class TransferPackets(unittest.TestCase):
    def test_independent_packets(self):
        packets = workflows.TRANSFER_294_CASES, workflows.CONFIRM_294_CASES
        self.assertEqual([len(p) for p in packets], [100, 100])
        self.assertEqual(len({c.prompt for p in packets for c in p}), 200)
        self.assertEqual(len({c.id for p in packets for c in p}), 200)
        for packet in packets:
            for c in packet:
                self.assertEqual(workflows.messages(c), [{"role": "user", "content": c.prompt}])
                self.assertIsInstance(c.expected, str)
                self.assertTrue(workflows.matches(c, c.expected))
                self.assertFalse(workflows.matches(c, ""))


class DirectionTests(unittest.TestCase):
    def test_backward_arithmetic(self):
        for q, answer in [
            ("A timer starts at 23:47 and runs for half an hour. What time does it end?", "00:17"),
            ("A workshop finished at 12:15 after an hour and a half. When did it start?", "10:45"),
            ("Count back four calendar days from March 2, 2024.", "2024-02-27"),
            ("A trip finished at 01:15 and lasted 90 minutes. What was its start time?", "23:45"),
            ("A coach reached the depot at 09:17 after 45 minutes. Departure time?", "08:32"),
            ("Doors open one and a half hours earlier than 11:00. Give 24-hour HH:MM.", "09:30"),
            ("At 13:29, move 2 minutes earlier. Give the time (24-hour).", "13:27"),
        ]:
            with self.subTest(q=q):
                self.assertEqual(solve(q).value, answer)
