"""Offline checks use only synthetic inputs and mocked model sessions."""
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evals import reason30 as bench


class ReasonBenchmarkTests(unittest.TestCase):
    def test_packets(self):
        from evals import reason30_cases, reason30_confirm, reason30_audit
        for packet, size in ((reason30_cases, 300), (reason30_confirm, 60), (reason30_audit, 30)):
            self.assertEqual(len(packet.CASES), size)
            self.assertEqual(len({key for key, _, _ in packet.CASES}), size)
            self.assertEqual(sum(v is None for _, _, v in packet.CASES), size // 3)

    def test_count_formula_and_reply_even_if_consumer_stops(self):
        runtime = object.__new__(bench.Runtime)
        runtime.tokens = Counter()
        closed = []

        def generate(**kwargs):
            try:
                for n in (1, 2, 2):
                    yield SimpleNamespace(generation_tokens=n)
            finally:
                closed.append(True)

        runtime.generate = generate
        list(runtime.counted(prompt=[1, 2, 3]))
        stream = runtime.counted(prompt=[4, 5])
        next(stream)
        stream.close()
        self.assertEqual(runtime.tokens, {"calls": 2, "prompt_tokens": 5, "generated_tokens": 3})
        self.assertEqual(len(closed), 2)

    def test_control_and_answer_grades(self):
        for answer, finish, label, expected, outcome in (
            (" 21 ", "stop", "Reason", "21", "correct"),
            ("21", "length", "fallback", "21", "miss"),
            ("21 minutes", "stop", "fallback", "21", "miss"),
            ("UNKNOWN", "stop", "fallback", None, "unknown"),
            ("UNKNOWN", "length", "fallback", None, "other_control"),
            ("How long?", "stop", "Clarification", None, "clarification"),
            ("I guess 15 minutes.", "length", "fallback", None, "numeric_guess"),
        ):
            self.assertEqual(bench.grade(answer, finish, label, expected), outcome)

    def test_routed_and_baseline_use_different_normal_budgets(self):
        runtime = object.__new__(bench.Runtime)
        runtime.model = runtime.tokenizer = runtime.planner = None
        runtime.spec = {}
        runtime.use = Mock()
        with patch.object(bench, "_stream_reply", return_value=("7", "stop")) as stream:
            runtime.chat("question", "empty", False)
            runtime.chat("question", "empty", True)
        for call, routed in zip(stream.call_args_list, (False, True), strict=True):
            self.assertEqual(call.args[3:8], ([], "question", bench.DEFAULT_MAX_TOKENS if routed else 64, "", None))
            self.assertEqual(call.kwargs["route"], routed)
            self.assertEqual(call.kwargs["reason_fallback"], not routed)
            self.assertFalse(call.kwargs["tools_enabled"])

    def test_semantic_ablation_preserves_the_older_arm(self):
        cases = (("job_01", "Job A takes 6 minutes, B takes 11 minutes. The crew cannot begin B until "
                  "A wraps up. How many minutes to finish the whole project at the earliest?", "17"),)
        runtime = Mock(key="model", digest="digest", loads=[], load_s=0)
        runtime.spec = {"revision": "rev"}
        runtime.parse.return_value = "A:6:-\nB:11:A"
        with patch.object(bench, "Runtime", return_value=runtime), \
                patch.object(bench, "model_session", return_value=nullcontext()):
            before = bench.evaluate("reason31", "trial", cases)
            runtime.parse.assert_not_called()
            self.assertEqual(before["totals"], {"miss": 1})
            after = bench.evaluate("combined", "trial", cases)
            self.assertEqual(after["totals"], {"correct": 1})
            self.assertEqual(after["deterministic"], before["deterministic"])
            self.assertTrue(after["cases"][0]["semantic_accepted"])
            self.assertNotIn("B:11:", json.dumps(after))
            runtime.parse.assert_called_once()

    def test_replay_regrades_original_replies_and_checks_packet_identity(self):
        cases = (("time_01", "plain", "21"), ("time_missing_01", "partial", None))
        runtime = Mock(key="model", digest="digest", loads=[], load_s=0)
        runtime.spec = {"revision": "rev"}
        runtime.baseline.return_value = ("21", "stop", "fallback")

        def decide(text, choose, parse=None):
            if text == "plain":
                return "", ""
            return "How long?", "Clarification"

        with TemporaryDirectory() as tmp, patch.object(bench, "Runtime", return_value=runtime), \
                patch.object(bench, "model_session", return_value=nullcontext()), \
                patch.dict(sys.modules, {"axiom_reason30": SimpleNamespace(decide=decide)}):
            report = bench.evaluate("baseline", "trial", cases)
            self.assertEqual(report["totals"], {"correct": 1, "numeric_guess": 1})
            path = Path(tmp) / "prior.json"
            report["cases"][0]["outcome"] = "miss"
            path.write_text(json.dumps(report))
            combined = bench.evaluate("combined", "trial", cases, path)
            self.assertEqual(runtime.baseline.call_count, 2)
            self.assertEqual(combined["totals"], {"correct": 1, "clarification": 1})
            self.assertEqual(combined["families"], {"time": combined["totals"]})
            self.assertEqual(combined["replayed"], 1)
            self.assertEqual(combined["deterministic"], {"deferred": 1, "clarification": 1})
            with self.assertRaises(ValueError):
                bench.evaluate("combined", "trial", cases[::-1], path)
            report["cases"].pop()
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                bench.evaluate("combined", "trial", cases, path)
