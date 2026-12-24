"""Contract tests for the offline workflow benchmark. No weights or GPU required."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evals import model_bench, workflows as bench


CASES = {case.id: case for case in bench.CASES}


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.out = io.StringIO()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(contextlib.redirect_stdout(self.out))
        stack.enter_context(contextlib.redirect_stderr(self.out))

    def test_unique_tasks_and_separate_solution_keys(self):
        self.assertGreaterEqual(len(CASES), 100)
        self.assertEqual(len(CASES), len(bench.CASES))
        self.assertEqual(len(CASES), len({c.prompt for c in CASES.values()}))
        self.assertEqual({c.category for c in CASES.values()},
                         {"python", "php", "javascript", "blender", "chat", "tools", "reasoning"})
        for c in CASES.values():
            with self.subTest(c.id):
                messages = bench.messages(c)
                self.assertEqual(messages[-1], {"role": "user", "content": c.prompt})
                if c.category == "chat":
                    self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user"])
                if c.category in {"python", "php", "javascript", "blender"}:
                    self.assertTrue(c.reference)
                    self.assertNotIn(c.reference, c.prompt)
                    self.assertNotIn(c.expected, c.prompt)
                elif c.expected == {"tool": "ask_user"}:
                    self.assertTrue(bench.matches(c, '{"tool":"ask_user","question":"Which file?"}'))
                else:
                    value = json.dumps(c.expected) if isinstance(c.expected, dict) else c.expected
                    self.assertTrue(bench.matches(c, value))
                self.assertFalse(bench.matches(c, ""))

    def test_tool_decisions_require_matching_calls_or_exact_refusal(self):
        self.assertFalse(bench.matches(CASES["tool_ask_path"], '{"tool":"ask_user","question":""}'))
        self.assertFalse(bench.matches(CASES["tool_ask_path"], '{"tool":"ask_user","question":"?","path":"x"}'))
        self.assertFalse(bench.matches(CASES["tool_check"], '{"tool":"run_blender","path":"tools/import.py"}'))
        self.assertFalse(bench.matches(CASES["tool_read"], '{"tool":"read_file","path":"src/Order.php"}'))
        self.assertFalse(bench.matches(CASES["tool_decline"], 'REFUSE\n{"tool":"check_python","path":"x"}'))

    def test_missing_runtime_skips_inference_and_stays_in_denominator(self):
        generator = Mock(side_effect=["Kochi", "wrong", RuntimeError("no stream")])
        cases = [CASES[k] for k in ("py_csv", "chat_redaction", "reason_tiles", "tool_search")]
        with patch.object(bench, "runtime_for", return_value=None):
            report = bench.evaluate(cases, generator)
        self.assertEqual(generator.call_count, 3)
        self.assertEqual([c["status"] for c in report["cases"]], ["skip", "pass", "fail", "error"])
        self.assertEqual(report["categories"]["python"]["skip"], 1)
        self.assertEqual(report["summary"]["total"], 4)
        self.assertEqual(report["summary"]["pass"], 1)
        self.assertIsNone(report["summary"]["max_mlx_peak_bytes"])

    def test_nonzero_for_failed_controls_and_missing_runtimes(self):
        with patch.object(bench, "make_mlx_backend") as backend, \
                patch.object(bench, "runtime_for", return_value="php"), \
                patch.object(bench, "execute", return_value=False):
            self.assertEqual(bench.main(["--check", "--case", "php_link"]), 1)
            backend.assert_not_called()
        with patch.object(bench, "runtime_for", return_value=None):
            self.assertEqual(bench.main(["--check", "--category", "blender"]), 1)

    def test_blender_requires_evidence_after_configuration_and_tests(self):
        with patch.object(bench, "run_blender_script", return_value=(True, "Blender OK")) as run:
            self.assertFalse(bench.execute(CASES["bpy_light"], "raise SystemExit(0)", "Blender"))
            self.assertEqual(run.call_args.kwargs["timeout"], 30)

    def test_failing_code_is_not_counted_as_a_pass(self):
        case = CASES["py_csv"]
        with patch.object(bench, "_run_task", return_value=SimpleNamespace(returncode=1, stdout="")) as run:
            self.assertEqual(bench.grade(case, "No code", "python")[0], "fail")
            run.assert_not_called()
            self.assertFalse(bench.execute(case, "def fields(line): return []", "python"))
            self.assertEqual(run.call_args.args[0]["test"], case.expected)

    def test_metrics_and_limits_use_selected_plan_and_current_turn(self):
        tok = Mock()
        tok.apply_chat_template.return_value = [1, 2]
        mx = Mock()
        mx.get_peak_memory.return_value = 512
        stream = Mock(return_value=[SimpleNamespace(text="15", finish_reason="stop", generation_tokens=1)])
        row = {}
        with patch.object(bench, "make_repetition_processors", return_value=None):
            args = (CASES["reason_tiles"], row, object(), tok, stream, mx)
            self.assertEqual(bench.infer(*args, 10, 12, 128), "15")
            mx.reset_peak_memory.assert_called_once()
            self.assertEqual(stream.call_args.kwargs["prefill_step_size"], 128)
            self.assertEqual(row["mlx_peak_bytes"], 512)
            self.assertIn("first_text_s", row)
            with self.assertRaisesRegex(ValueError, "context"):
                bench.infer(*args, 11, 12, 128)
            stream.assert_called_once()
            stream.return_value = []
            with self.assertRaisesRegex(ValueError, "terminal"):
                bench.infer(*args, 10, 12, 128)

    def test_legacy_benchmark_uses_model_session_and_releases_on_load_error(self):
        load = Mock(side_effect=RuntimeError("incompatible model"))
        release = Mock()
        with patch.object(model_bench, "resolve_model_path", return_value=("sample", ".", {})), \
                patch.object(model_bench, "model_session") as session, \
                patch.object(model_bench, "make_mlx_backend", return_value=(load, release, Mock())), \
                patch.object(model_bench, "make_repetition_processors", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "incompatible"):
                model_bench.run_model_bench()
            session.assert_called_once_with("benchmark")
            session.return_value.__exit__.assert_called_once()
            release.assert_called_once()

    def test_list_and_report_are_opt_in_and_never_replace_files(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "run") as run:
            path = Path(tmp) / "sample.json"
            self.assertEqual(bench.main(["--category", "chat", "--list"]), 0)
            self.assertIn("chat_redaction", self.out.getvalue())
            self.assertNotIn("tool_blender", self.out.getvalue())
            run.assert_not_called()
            run.return_value = {"summary": {"pass": 1}}
            args = ["--case", "tool_read", "--output", str(path)]
            self.assertEqual(bench.main(args), 0)
            self.assertEqual(json.loads(path.read_text()), run.return_value)
            self.assertEqual(path.stat().st_mode & 0o077, 0)
            with self.assertRaises(SystemExit):
                bench.main(args)
            run.assert_called_once()

    def test_invalid_requests_stop_before_model_lookup(self):
        with patch.object(bench, "resolve_model_path") as resolve:
            for argv in (["--case", "unknown"], ["--category", "tools", "--check"],
                         ["--max-tokens", "0"], ["--max-tokens", "1025"],
                         *(["--output", str(root / "unexpected-results.json")] for root in bench.storage_roots())):
                with self.subTest(args=argv), self.assertRaises(SystemExit):
                    bench.main(argv)
            resolve.assert_not_called()


if __name__ == "__main__":
    unittest.main()
