"""Synthetic prompt, scoring, and sandbox boundary checks. No weights or code execution."""
import ast
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evals import nano30_tasks as tasks


class HeldTasks(unittest.TestCase):
    def test_input_seal_and_all_24_reference_functions_are_admissible(self):
        cases = tasks.packet()
        self.assertEqual(tasks.Counter(map(tasks.subset, cases)), {"code": 24, "route": 12, "arithmetic": 12})
        for row in cases:
            if row["suite"] == "code":
                self.assertIsNotNone(tasks.admissible(row["expected"]))
        with patch.object(tasks.prepare, "held", return_value=([], cases)), self.assertRaises(ValueError):
            tasks.packet()

    def test_no_metadata_or_duplicate_position(self):
        with self.assertRaises(ValueError):
            tasks.generate(tasks.KEY, [dict(prompt="x", expected="x")]*48)
        with self.assertRaises(ValueError):
            tasks.generate(tasks.KEY, ["short"]*47)
        rows = [dict(index=i, prompt_tokens=3, generation_tokens=tasks.CAP,
                     answer="example", stopped=False) for i in range(48)]
        info = dict(weights="pin")
        arm = dict(key=tasks.KEY, info=info, rows=rows)
        self.assertEqual(tasks.validate(arm, tasks.KEY, info), rows)
        with self.assertRaises(ValueError):
            tasks.validate(arm, tasks.KEY, dict(weights="other"))
        for update in (dict(index=1), dict(prompt_tokens=2048-95), dict(generation_tokens=97),
                       dict(generation_tokens=95), dict(answer=None)):
            invalid = [dict(rows[0], **update), *rows[1:]]
            with self.subTest(change=update), self.assertRaises(ValueError):
                tasks.validate(dict(arm, rows=invalid), tasks.KEY, info)

    def test_96_token_peer_cap_and_early_stop(self):
        tok = SimpleNamespace(decode=lambda ids, **kwargs: "A"*len(ids))
        self.assertEqual(tasks.decode(tok, {5}, [(5, None)]), ("", True, 1))
        self.assertEqual(tasks.decode(tok, {5}, [(1, None)]*95+[(5, None)]), ("A"*95, True, 96))
        self.assertEqual(tasks.decode(tok, {5}, [(1, None)]*100), ("A"*96, False, 96))
        with self.assertRaises(ValueError):
            tasks.decode(tok, {5}, [(1, None)])

    def test_two_base_formats_and_non_thinking_chat_use_the_same_budget(self):
        steps = Mock(return_value=[(1, None), (9, None)])
        mx = Mock(array=tuple)
        tok = Mock(eos_token_ids={9})
        tok.decode.return_value = "A"
        tok.encode.return_value.ids = [1, 2]
        plain = dict(repo="repo", revision="base", weights="w", format="plain", precision="fp16")
        chat = dict(revision="q", snapshot_sha256="s", precision="4bit", format="chat", enable_thinking=False)
        modules = {"mlx_lm": SimpleNamespace(), "mlx_lm.generate": SimpleNamespace(generate_step=steps)}
        with patch.dict(sys.modules, modules), patch.object(tasks.raw, "configure_offline_env"), \
                patch.object(tasks.raw, "_reference", return_value=(None, tok, chat)), \
                patch.object(tasks.raw.axiom_models, "pinned_snapshot", return_value=("q", "s")), \
                patch.object(tasks.raw, "encode_chat", return_value=[3, 2]) as encode, \
                patch.object(tasks.peers, "_load", return_value=(None, tok, 9, plain)):
            for key in (*tasks.peers.REPOS, tasks.raw.QWEN):
                answer, info = tasks.load(key, mx)
                self.assertEqual(answer("Q"), (2, ("A", True, 2)))
                self.assertEqual(steps.call_args.kwargs["max_tokens"], 96)
                self.assertEqual(info, chat if key == tasks.raw.QWEN else plain)
            encode.assert_called_once_with(tok, [dict(role="user", content="Q")], enable_thinking=False)

    def test_accepts_whole_pure_functions_only(self):
        code = "def process(values: list[int]) -> list[int]:\n    return sorted(x*x for x in values if x < 0)"
        fence = chr(96)*3
        self.assertEqual(tasks.admissible(fence+"python\n"+code+"\n"+fence), tasks.admissible(code))
        self.assertIsNotNone(tasks.admissible(
            "def process(v):\n    out=[]\n    for x in v:\n        if x>0: out.append(x+1)\n    return out"))
        for snippet in ("", "pass", "import sys\n"+code, code+"\nprocess([])", "@sorted\n"+code,
                        code+"\n"+code, code.replace("process", "other"), "def process(v=print()): return v",
                        "def process(v: open('file')): return v", "def process(v): return __builtins__",
                        "def process(v): return v.__class__", "def process(v): return globals()",
                        "def process(v): return v.pop()", "def process(v): return eval(v)",
                        "def process(v): return list(map(print, v))", "def process(v): return sorted(v, key=input)",
                        "def process(v): return list(map(open, v))", "def process(v): return list(map(eval, v))",
                        "def process(v): import os; return 1", "def process(v): return 2**v",
                        "def process(v): sum=print; return sum(v)", "def process(v): return process(v)",
                        "def process(values): values.append(2); return values", "Explanation\n"+code):
            with self.subTest(snippet=snippet):
                self.assertIsNone(tasks.admissible(snippet))

    def test_sandbox_modules_separate_and_startup_errors_propagate(self):
        code = "def process(values): return values"
        tests = "assert process([3]) == [3]"
        markers = ["passed", "wrong"]

        def runner(command, root, timeout):
            self.assertEqual(command[1:4], ["-I", "-B", "-S"])
            self.assertLessEqual(timeout, 5)
            self.assertEqual((root/"candidate.py").read_text(), code)
            script = Path(command[-1]).read_text()
            self.assertIn(tests, script)
            self.assertIn("resource.RLIMIT_CPU", script)
            self.assertIn("sys.settrace(guard)", script)
            self.assertNotIn("resource.RLIMIT_DATA", script)
            self.assertNotIn(code, script)
            ast.parse(script)
            return SimpleNamespace(returncode=0, stdout="passed\n")

        with patch.object(tasks.secrets, "token_hex", side_effect=markers), \
                patch.object(tasks, "run_isolated", side_effect=runner):
            self.assertTrue(tasks.execute(code, tests))
        for failure in [SimpleNamespace(returncode=1, stdout="sandbox-exec: failed"),
                        SimpleNamespace(returncode=0, stdout="")]:
            with patch.object(tasks, "run_isolated", return_value=failure), self.assertRaises(RuntimeError):
                tasks.execute(code, tests)

    def test_bad_positive_control_stops_all_submission_checks(self):
        verify = Mock(return_value=False)
        with patch.object(tasks, "execute", verify), self.assertRaises(ValueError):
            tasks.grade_code([dict(suite="code", expected="def process(x): return x", tests="assert 1")], {})
        verify.assert_called_once()

    def test_positive_controls_run_once_and_recount_never_executes(self):
        cases = tasks.packet()
        arms = {k: [dict(answer="") for _ in cases] for k in tasks.MODELS}
        with TemporaryDirectory() as root, patch.object(tasks, "read", return_value=(cases, arms)), \
                patch.object(tasks, "PIN", Path(root)/"first.json"), \
                patch.object(tasks, "REPORT", Path(root)/"scores.json"), \
                patch.object(tasks, "VERDICTS", Path(root)/"checks.json"), \
                patch.object(tasks.prepare.prior.prior.prior.old, "files", return_value={"test": "sha"}), \
                patch.object(tasks, "execute", return_value=True) as check, redirect_stdout(StringIO()):
            tasks.PIN.write_text("test")
            first = tasks.assess(True)
            self.assertEqual(first["positive_controls"], 24)
            self.assertEqual(first["code_status"][tasks.KEY], {"rejected": 24})
            self.assertEqual(tasks.assess(), first)
            self.assertEqual(check.call_count, 24)
            tasks.VERDICTS.write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                tasks.assess()
            with self.assertRaises(FileExistsError):
                tasks.assess(True)

    def test_paired_gains_and_losses_and_exact_reasoning(self):
        cases = [dict(id="c", suite="code"), dict(id="a", suite="reason", prompt="A register reads 5", expected="13"),
                 dict(id="r", suite="reason", prompt="Routes by stop\n", expected="Mill")]
        arms = {k: [dict(answer="def process(x): return x"), dict(answer=" 13\n"), dict(answer="mill")]
                for k in tasks.MODELS}
        votes = {k: {"c": "failed"} for k in tasks.MODELS}
        votes[tasks.KEY]["c"] = "passed"
        arms[tasks.KEY][1]["answer"] = "It is 13"
        arms[tasks.KEY][2]["answer"] = "Mill"
        report = tasks.scores(cases, arms, votes)
        self.assertEqual(report["code"]["raw"]["gains"], 1)
        self.assertEqual(report["reason"]["raw"]["losses"], 1)
        self.assertEqual(report["reason"]["raw"]["gains"], 1)
        self.assertEqual(report["route"]["counts"][tasks.KEY], 1)
        self.assertEqual(report["arithmetic"]["counts"][tasks.KEY], 0)
        votes[tasks.BASE]["c"] = "rejected"
        with self.assertRaises(ValueError):
            tasks.scores(cases, arms, votes)


if __name__ == "__main__":
    unittest.main()
