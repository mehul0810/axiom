"""Check scoring, failure isolation and accounting across assisted batches."""

import contextlib
from dataclasses import asdict, replace
import hashlib
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evals import workflows as bench


class AssistedBenchTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        self.tasks = {case.id: case for case in bench.CASES}

    def test_original_packet_and_strict_checks_are_unchanged(self):
        packet = json.dumps([asdict(c) for c in bench.CASES], sort_keys=True).encode()
        self.assertEqual(hashlib.sha256(packet).hexdigest(),
                         "feebdc56605d8bb8b637f71a26713a0bd459acadffbc1812886cc618e227a734")
        for name in ("reason_tiles", "tool_restrict", "chat_title"):
            case = self.tasks[name]
            self.assertEqual(bench.grade(case, case.expected + ".", None, feedback=True)[0], "fail")

    def test_separate_followup_packet_and_multi_turn_history(self):
        cases = bench.FOLLOWUP_CASES
        frozen = json.dumps([asdict(c) for c in cases], sort_keys=True).encode()
        self.assertEqual(hashlib.sha256(frozen).hexdigest(),
                         "b83fb0d9f1fe082fbb556dac04487199a51dc4fcbd8ee28e1242f788c732c414")
        self.assertEqual(len(cases), 15)
        self.assertEqual(sum(bool(c.reference) for c in cases), 6)
        for case in cases:
            if case.category == "chat":
                self.assertEqual(len(bench.messages(case)), 5)
                self.assertFalse(bench.matches(case, case.expected + "."))
        with patch.object(bench, "run") as run:
            self.assertEqual(bench.main(["--followup", "--list"]), 0)
            for args in (["--followup", "--transfer"], ["--followup", "--case", "py_batch"],
                         ["--case", cases[0].id]):
                with self.assertRaises(SystemExit):
                    bench.main(args)
            run.assert_not_called()

    def test_no_expected_result_or_hidden_assertion_in_repair(self):
        case = replace(self.tasks["py_batch"], expected="assert secret_solution()", reference="private_answer")
        runtime = SimpleNamespace(returncode=1, stdout="assert secret_solution()\nTypeError: private_answer")
        answer = "```python\npass\n```"
        with patch.object(bench, "_run_task", return_value=runtime):
            status, detail = bench.grade(case, answer, "python", feedback=True)
        self.assertEqual((status, detail), ("fail", "TypeError"))
        plain = bench.messages(case)
        guided = bench.assisted_messages(plain, {"answer": answer, "detail": detail})
        self.assertEqual(plain, bench.messages(case))
        self.assertEqual(guided[-2]["content"], answer)
        self.assertIn("TypeError", guided[-1]["content"])
        self.assertNotIn("secret_solution", str(guided))
        self.assertNotIn("private_answer", str(guided))
        self.assertEqual(bench._failure_label("print a secret"), "")

    def test_assisted_tools_keep_one_system_message_and_original_policy(self):
        plain = bench.messages(self.tasks["tool_check"])
        messages = bench.assisted_messages(plain)
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn(bench.TOOL_POLICY, messages[0]["content"])
        self.assertEqual(messages[1], plain[1])

    def test_one_retry_only_on_executable_failures_with_aggregate_cost(self):
        cases = [self.tasks[name] for name in ("chat_title", "py_batch", "php_link", "bpy_light",
                                               "js_toggle", "tool_restrict", "reason_tiles", "py_duration")]
        calls = []

        def batch(group, args, key, purpose, previous=None, *, domain=None):
            self.assertIsNone(domain)
            calls.append((key, [c.id for c in group]))
            rows = []
            for c in group:
                status, detail = {"bpy_light": ("fail", "TimeoutExpired"),
                                  "php_link": ("skip", "runtime missing"),
                                  "js_toggle": ("error", "blocked"),
                                  "py_duration": ("pass", "")}.get(c.id, ("fail", "missing code block"))
                if previous:
                    status, detail = "pass", ""
                rows.append(dict(id=c.id, category=c.category, status=status, detail=detail, answer="pass",
                                 model=key, first_text_s=.1, inference_s=.5, elapsed_s=.75,
                                 mlx_peak_bytes=2 if previous else 3, prompt_tokens=40, generated_tokens=10))
            return {"model": key}, rows

        models = [dict(key=k, installed=True, capabilities=["chat", "code"]) for k in ("qwen3-4b", "qwen35-4b")]
        args = SimpleNamespace(check=False, assist=True, model=None, max_tokens=384)
        with patch("axiom_assist.list_models", return_value=models), patch.object(bench, "run_batch", batch):
            report = bench.run(cases, args)
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[-1], ("qwen35-4b", ["py_batch"]))
        self.assertEqual(report["first_pass"]["pass"], 1)
        self.assertEqual(report["summary"]["pass"], 2)
        self.assertEqual(report["summary"]["error"], 1)
        self.assertEqual(report["summary"]["skip"], 1)
        self.assertEqual([c["id"] for c in report["cases"]], [c.id for c in cases])
        row = report["cases"][1]
        self.assertEqual([a["model"] for a in row["attempts"]], ["qwen3-4b", "qwen35-4b"])
        self.assertEqual((row["inference_s"], row["elapsed_s"], row["mlx_peak_bytes"]), (1, 1.5, 3))
        self.assertEqual((row["prompt_tokens"], row["generated_tokens"]), (80, 20))

    def test_controls_and_mixed_packet_ids_are_rejected_before_inference(self):
        for flags in (["--check", "--assist"], ["--transfer", "--case", "py_batch"],
                      ["--case", "py_batch", "--case", bench.TRANSFER_CASES[0].id]):
            with patch.object(bench, "run") as run, self.assertRaises(SystemExit):
                bench.main(flags)
            run.assert_not_called()
