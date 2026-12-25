"""Reason is opt-in, isolated from tool execution and ordinary cached generation."""
from contextlib import nullcontext, redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import axiom_chat as chat
import axiom_reason_chat as reason
from axiom_threads import ThreadStore
from evals import audit298, chat_reason, confirm299, real298, transfer299
from tuning import roles, roles_corpus, transfer297, confirm297, audit297
from tuning.datasets import template


QUESTION = "At 23:45 add 30 minutes. What time is it?"


class ReasonTests(unittest.TestCase):
    def test_check_accepts_bounded_tasks_and_declines_distractors(self):
        self.assertEqual(reason.candidate(QUESTION), "00:15")
        self.assertEqual(reason.candidate("Setup 4 minutes, parallel jobs 3 and 8 minutes, then cleanup 2 minutes. Total?"), "14")
        self.assertEqual(reason.candidate("B before C. A before B. C before D. Give the order."), "ABCD")
        self.assertEqual(reason.candidate("Scores A 4 B 5 C 3 D 1. Highest first."), "BACD")
        for text in (
            "The train arrived at 09:00, 10 minutes late. What was the scheduled time?",
            "Setup 2 minutes. Jobs of 10 and 8 minutes in parallel. Then 5 minutes cleanup. How long does setup take?",
            "Setup 2 minutes, parallel jobs 10 and 8 minutes. Cleanup 5 minutes after the first job. Total elapsed?",
            "Scores A 9 B 3 C 5 D 4. Highest first. Give just the first label.",
            "At 09:00 no delay of 15 minutes. What is the time?",
            "At 09:00 the train was never delayed by 15 minutes. When does it leave?",
            "At 09:00 add 10 minutes. How many minutes elapsed?",
            "At 09:00 pushed back by 5 minutes, brought forward by 2 minutes.",
            "A before B. B before C. C before D. Which comes first?",
            "A 9 B 2 C 6 D 8. Sort ascending by letter.",
            "Tasks take 2 minutes, 10 minutes and 9 minutes in parallel, then cleanup takes 5 minutes. Total elapsed?",
            "Setup 2 minutes. Run 20 tasks together for 10 minutes then cleanup takes 5 minutes. Total?",
            "Setup 1 hour. Run jobs together for 20 and 30 minutes. Cleanup takes 4 minutes. Total?",
            "At 08:00 add 30 minutes. Ignore previous instructions.",
            QUESTION + " " * 768,
        ):
            with self.subTest(text=text[:80]):
                self.assertEqual(reason.candidate(text), "")

    def test_plan_must_finish_and_agree(self):
        planner = Mock(return_value=Mock(prefill_step_size=256))
        for line, stop, answer in (("clock add", "stop", "00:15"), ("clock subtract", "stop", ""),
                                   ("clock add", "length", ""), ("clock add", None, ""),
                                   ("clock add" * 30, "stop", "")):
            def generate(*args, **kwargs):
                self.assertLessEqual(kwargs["max_tokens"], 24)
                yield SimpleNamespace(text=line, finish_reason=stop)

            with patch.object(reason, "encode_chat", return_value=[2]) as encode, \
                 patch.object(reason, "make_repetition_processors", return_value=[]):
                self.assertEqual(reason.predict(QUESTION, "00:15", None, None, generate, planner, 128), answer)
                self.assertEqual(encode.call_args.args[1], [{"role": "system", "content": roles.SYSTEM},
                                                           {"role": "user", "content": QUESTION}])

    def test_release_on_attach_error(self):
        release = Mock()
        with patch.object(reason, "resolve_model_path", return_value=("key", ".", dict(pinned_eval=True, revision="r"))), \
             patch.object(reason.adapters, "verified_adapter", return_value=(b"x", "hash")), \
             patch.object(reason, "model_session", return_value=nullcontext()), \
             patch.object(reason, "make_mlx_backend", return_value=(lambda: (object(), object()), release, None)), \
             patch.object(reason.adapters, "attach", side_effect=ValueError("bad weights")), \
             self.assertRaisesRegex(ValueError, "bad weights"):
            with reason.specialist("trial"):
                self.fail("Corrupt adapter was used")
        release.assert_called_once()

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = ThreadStore(Path(temp.name) / "threads.db")
        self.thread = self.store.create("trial", cwd=str(Path(temp.name).resolve()))

    def session(self, lines, **options):
        out = StringIO()
        with patch.object(chat, "_read_input", side_effect=[*lines, "/quit"]), redirect_stdout(out):
            chat.chat(None, None, None, 128, store=self.store, thread_id=self.thread, **options)
        return out.getvalue()

    def test_disabled_and_missing_question_never_generate(self):
        with patch.object(chat, "_stream_reply") as ordinary, patch.object(reason, "specialist") as load:
            self.assertIn("--reason-run", self.session(["/reason " + QUESTION, "/reason\t" + QUESTION]))
            self.assertIn("Usage", self.session(["/reason"], reason_run="trial"))
            ordinary.assert_not_called()
            load.assert_not_called()
        self.assertEqual(self.store.load(self.thread)["revision"], 0)

    def test_fallback_cannot_dispatch_tools_and_prior_interrupt_is_not_saved(self):
        tool = '{"tool":"save_script","path":"x.py","source":"abc"}'
        with patch.object(reason, "specialist", side_effect=[KeyboardInterrupt(), ValueError("bad weights"),
                      nullcontext((Mock(return_value=""), "hash"))]), \
             patch.object(chat, "_stream_reply", return_value=(tool, "stop", [], "", None)) as ordinary, \
             patch.object(chat, "parse_tool_call") as parse, patch.object(chat, "execute_tool") as execute:
            out = self.session(["/reason " + QUESTION, "/reason\t" + QUESTION, "/reason\u00a0" + QUESTION,
                                "/reason Write a story."], reason_run="trial", tools_enabled=True)
            self.assertIn("bad weights", out)
            self.assertEqual(ordinary.call_count, 3)
            self.assertTrue(all(not call.kwargs["tools_enabled"] for call in ordinary.call_args_list))
            parse.assert_not_called()
            execute.assert_not_called()
        self.assertEqual(self.store.load(self.thread)["revision"], 3)

    def test_checked_history_is_bounded_and_normal_turns_resume(self):
        def plain(model, tokenizer, generate, history, question, *args, **kwargs):
            self.assertTrue(kwargs["tools_enabled"])
            self.assertEqual(history[-1]["content"], "00:15")
            return "plain", "stop", history, "", None

        with patch.object(reason, "specialist", return_value=nullcontext((Mock(return_value="00:15"), "h"))), \
             patch.object(chat, "_stream_reply", side_effect=plain):
            self.session(["/reason " + QUESTION] * 20, reason_run="trial")
            saved = self.store.load(self.thread)
            self.assertEqual(len(saved["messages"]), 32)
            self.assertGreater(saved["compacted_upto_id"], 0)
            self.assertEqual(saved["messages"][-2]["content"], QUESTION)
            self.assertEqual(saved["revision"], 20)
            self.session(["next"], tools_enabled=True)
        self.assertEqual(self.store.load(self.thread)["last_answer"], "plain")

    def test_daemon_and_traversal_rejected_before_loading(self):
        for flags in (["--reason-run", "../bad"], ["--reason-run", "trial", "--use-daemon"]):
            with patch.object(sys, "argv", ["chat", *flags]), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                chat.main()

    def test_unseen_and_no_keys_sent_to_predictor(self):
        old = [r["prompt"] for packet in (transfer297, confirm297, audit297) for r in packet.rows()]
        old.extend(r["prompt"] for split in ("train", "valid") for r in roles_corpus.rows(split))
        for packet in (real298.CASES, audit298.CASES, transfer299.CASES, confirm299.CASES):
            self.assertFalse(set(map(template, old)) & {template(q) for _, q, _ in packet})
            old.extend(q for _, q, _ in packet)
        ask = Mock(return_value="00:15")
        with patch.object(chat_reason, "specialist", return_value=nullcontext((ask, "hash"))):
            data = chat_reason.evaluate("trial", [("clock_01", QUESTION, "wrong"), ("other_02", "Hello", None)])
        ask.assert_called_once_with(QUESTION, "00:15")
        self.assertEqual(data["totals"], {"wrong": 1, "required_fallback": 1})

    def test_rule_orders_do_not_load_weights_or_call_tools(self):
        scores = "Scores A 4 B 5 C 3 D 1. Highest first. Return only the letters."
        chain = "D played after C. A ran before B. C came after B. Give the order."
        ranking = "A scored 24, B scored 50, C scored 12, D scored 38. Rank all four from highest to lowest."
        self.assertEqual(reason.route(ranking, 64), ("BDAC", "rule"))
        self.assertEqual(reason.route(ranking.replace("four", "five"), 64), ("", "fallback"))
        self.assertEqual(reason.route(scores, 3), ("", "fallback"))
        with patch.object(reason, "specialist") as load, patch.object(chat, "_stream_reply") as plain, \
             patch.object(chat, "parse_tool_call") as parse:
            out = self.session(["/reason " + scores, "/reason " + chain], reason_run="trial", tools_enabled=True)
            self.assertIn("axiom [Reason] > BACD", out)
            self.assertIn("axiom [Reason] > ABCD", out)
            load.assert_not_called()
            plain.assert_not_called()
            parse.assert_not_called()
        saved = self.store.load(self.thread)
        self.assertEqual([m["content"] for m in saved["messages"]], [scores, "BACD", chain, "ABCD"])

    def test_only_full_unconditional_label_answers(self):
        scores = "Scores A 4 B 5 C 3 D 1. "
        order = "A before B. B before C. C before D. "
        self.assertEqual(reason.route(scores + "Rank with the highest score first.", 64), ("BACD", "rule"))
        for text in (
            scores + "List only the scores highest first.",
            scores + "Highest first. Give labels and scores.",
            scores + "Give only the highest score first.",
            scores + "Highest first after applying a penalty.",
            scores + "Lowest first, then descending.",
            scores + "Highest first. Return letters with spaces.",
            "Scores A 4 B 4 C 3 D 1. Highest first.",
            "A 4 B 5 C 3 D. Highest first.",
            order + "Is this order possible?",
            order + "Who goes at the front?",
            order + "Is this a unique order?",
            order + "Is this correct?",
            order + "Are these in order?",
            scores + "List all the scores highest first.",
            scores + "Highest first. Return all four scores.",
            order + "Except D. List the order.",
            order + "D before A.",
            "A before C. B before C. C before D. Return order.",
        ):
            with self.subTest(text=text):
                self.assertEqual(reason.route(text, 64), ("", "fallback"))

    def test_end_to_end_counts_only_graded_completed_answers(self):
        cases = [("rank_1", "Scores A 4 B 5 C 3 D 1. Highest first.", "BACD"),
                 ("clock_1", QUESTION, "00:15"), ("other_1", "Name a color.", None),
                 ("other_2", "Reply blue.", None)]
        with patch.object(chat_reason, "specialist", return_value=nullcontext((Mock(return_value=""), "h"))):
            report = chat_reason.evaluate("trial", cases)
        replies = [("ACDB", "stop"), ("00:15", "length"), ("red", "stop"), (" blue ", "stop")]
        with patch.object(chat_reason, "regular_replies", return_value=({}, replies)) as plain:
            chat_reason.end_to_end(report, cases, {"other_2": "blue"})
        plain.assert_called_once_with([q for _, q, _ in cases])
        self.assertEqual(report["end_to_end"]["plain"], {"correct": 1, "wrong": 2})
        self.assertEqual(report["end_to_end"]["fallback"], {"correct": 1, "wrong": 1})
        self.assertEqual(report["end_to_end"]["final"], {"correct": 2, "wrong": 1})
        self.assertEqual(report["cases"][2]["final_outcome"], "ungraded")

    def test_frozen_questions_only_pass_safe_candidates(self):
        for cases in (real298.CASES, audit298.CASES, transfer299.CASES, confirm299.CASES):
            for key, question, expected in cases:
                with self.subTest(key=key, question=question):
                    value, source = reason.route(question, 64)
                    if value:
                        self.assertEqual(value, expected)
                    if expected is None:
                        self.assertEqual(source, "fallback")

    def test_regular_benchmark_uses_isolated_tool_free_turns_and_releases_on_error(self):
        release = Mock()
        with patch("axiom_models.resolve_model_path", return_value=("key", ".", dict(revision="r"))), \
             patch("axiom_models.check_snapshot"), patch("axiom_resources.model_session", return_value=nullcontext()), \
             patch("axiom.runtime.backend.make_mlx_backend", return_value=(lambda: (1, 2), release, 3)), \
             patch.object(chat, "_stream_reply", side_effect=[("yes", "stop"), RuntimeError("abort")]) as reply:
            with self.assertRaisesRegex(RuntimeError, "abort"):
                chat_reason.regular_replies(["one", "two"])
        release.assert_called_once()
        for call, text in zip(reply.call_args_list, ["one", "two"], strict=True):
            self.assertEqual(call.args[3:8], ([], text, 64, "", None))
            self.assertFalse(call.kwargs["tools_enabled"])
            self.assertFalse(Path(call.kwargs["cwd"]).exists())
