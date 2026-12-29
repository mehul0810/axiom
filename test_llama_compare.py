"""Offline llama.cpp protocol checks. No weights, native processes or GPU required."""
import hashlib
from pathlib import Path
from subprocess import CompletedProcess
import tempfile
import unittest
from unittest.mock import patch

from evals import llama_compare as worker
from evals.llama_compare import _verify_runtime


def completion(text=b"ok [end of text]\n\n\n", count=4):
    stderr = (f"common_perf_print:        eval time =    10.00 ms /     1 runs\n"
              f"common_perf_print:       total time =    30.00 ms /     {count} tokens\n")
    return CompletedProcess([], 0, text, stderr.encode())


class LlamaCompareTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.model = self.root / "model.gguf"
        self.model.write_bytes(b"test")
        self.row = dict(id="example", ids=[4, 7, 11], rendered="exact\\n日本語\n")
        self.enterContext(patch.object(worker, "GGUF_SIZE", 4))
        self.enterContext(patch.object(worker, "GGUF_SHA256", hashlib.sha256(b"test").hexdigest()))
        self.runtime = self.enterContext(patch.object(worker, "_verify_runtime"))
        self.capacity = self.enterContext(patch.object(worker, "plan_model"))
        self.planner = self.enterContext(patch.object(worker, "Planner")).return_value
        self.planner.return_value.check.return_value.profile = "normal"
        self.process = self.enterContext(patch.object(worker.subprocess, "run"))
        self.enterContext(patch.object(worker.time, "perf_counter", side_effect=[0.1, 0.8]))

    def rows(self):
        return list(worker.llama_rows(self.root, self.model, [self.row], 384, 2048))

    def test_exact_prompt_and_decoding(self):
        expected = self.row["rendered"].encode()

        def run(cmd, **kwargs):
            self.assertIn("--offline", cmd)
            self.assertIn("--no-escape", cmd)
            self.assertNotIn("HF_TOKEN", kwargs["env"])
            self.assertNotIn("LLAMA_ARG_LOG_FILE", kwargs["env"])
            self.assertNotIn(self.row["rendered"], cmd)
            if cmd[0].name == "llama-tokenize":
                self.assertEqual(cmd[-2:], ["--ids", "--stdin"])
                self.assertEqual(kwargs["input"], expected)
                return CompletedProcess(cmd, 0, b"[4, 7, 11]\n", b"")
            self.assertEqual(cmd[0].name, "llama-completion")
            self.assertIn("--no-conversation", cmd)
            for key, value in [("--temp", "0"), ("--repeat-last-n", "20"),
                               ("--repeat-penalty", "1.08"), ("-n", "384"), ("-c", "2048")]:
                self.assertEqual(cmd[cmd.index(key) + 1], value)
            self.assertEqual(Path(cmd[cmd.index("--binary-file") + 1]).read_bytes(), expected)
            return completion()

        self.process.side_effect = run
        result, = self.rows()
        self.assertEqual(result["answer"], "ok")
        self.assertEqual(result["finish_reason"], "stop")
        self.assertEqual(result["generation_tokens"], 2)
        self.assertEqual(result["prompt_ids_sha256"], worker.digest(self.row["ids"]))
        self.assertAlmostEqual(result["wall_seconds"], 0.7)
        self.assertEqual(result["seconds"], 0.03)
        self.assertEqual(result["decode_tps"], 100)
        self.assertFalse(self.process.call_args.kwargs["cwd"].exists())

    def test_wrong_ids_or_changed_model_prevent_inference(self):
        self.process.return_value = CompletedProcess([], 0, b"[4, 8, 11]", b"")
        with self.assertRaisesRegex(ValueError, "token mismatch"):
            self.rows()
        self.process.assert_called_once()
        self.model.write_bytes(b"fake")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.rows()
        self.process.assert_called_once()

    def test_runtime_rechecked_between_tokenization_and_inference(self):
        self.runtime.side_effect = [None, None, ValueError("changed runtime")]
        self.process.return_value = CompletedProcess([], 0, b"[4,7,11]", b"")
        with self.assertRaisesRegex(ValueError, "changed runtime"):
            self.rows()
        self.process.assert_called_once()

    def test_reject_unreviewed_runtime(self):
        with self.assertRaisesRegex(ValueError, "reviewed"):
            _verify_runtime(self.root)

    def test_budget_and_pressure(self):
        self.row["ids"] = [1] * 1665
        with self.assertRaisesRegex(ValueError, "overflow"):
            self.rows()
        self.process.assert_not_called()
        self.row["ids"] = [1, 2]
        self.process.return_value = CompletedProcess([], 0, b"[1,2]", b"")
        self.planner.return_value.check.return_value.profile = "low"
        self.planner.return_value.check.return_value.reason = "low power mode"
        with self.assertRaisesRegex(RuntimeError, "pressure"):
            self.rows()
        self.process.assert_called_once()

    def test_temporary_pressure_rechecks_before_generation(self):
        from types import SimpleNamespace
        self.process.side_effect = [CompletedProcess([], 0, b"[4,7,11]", b""), completion()]
        self.planner.return_value.check.side_effect = [
            SimpleNamespace(profile="low", reason="rising swap"),
            SimpleNamespace(profile="low", reason="high swap use"),
        ]
        with patch.object(worker.time, "sleep") as sleep:
            self.assertEqual(self.rows()[0]["micro_batch"], 128)
        sleep.assert_called_once_with(10)
        # Initial verification, tokenizer, post-wait recheck and completion.
        self.assertEqual(self.runtime.call_count, 4)

    def test_critical_pressure_during_wait_stops_immediately(self):
        from types import SimpleNamespace
        self.process.return_value = CompletedProcess([], 0, b"[4,7,11]", b"")
        self.planner.return_value.check.side_effect = [
            SimpleNamespace(profile="low", reason="rising swap"),
            RuntimeError("critical memory pressure"),
        ]
        with patch.object(worker.time, "sleep") as sleep, patch.object(worker.sys, "stderr"):
            with self.assertRaisesRegex(RuntimeError, "critical memory pressure"):
                self.rows()
        sleep.assert_called_once_with(10)
        self.process.assert_called_once()

    def test_persistent_pressure_never_generates(self):
        plan = self.planner.return_value.check.return_value
        plan.profile, plan.reason = "low", "rising swap"
        self.process.return_value = CompletedProcess([], 0, b"[4,7,11]", b"")
        with patch.object(worker.time, "sleep") as sleep, patch.object(worker.sys, "stderr"):
            with self.assertRaisesRegex(RuntimeError, "rising swap"):
                self.rows()
        self.assertEqual(sleep.call_count, 18)
        self.process.assert_called_once()

    def test_stable_swap_uses_bounded_low_profile(self):
        plan = self.planner.return_value.check.return_value
        plan.profile = "low"
        plan.reason = "high swap use"
        self.process.side_effect = [CompletedProcess([], 0, b"[4,7,11]", b""), completion()]
        self.assertEqual(self.rows()[0]["micro_batch"], 128)
        args = self.process.call_args.args[0]
        for flag in ("-b", "-ub"):
            self.assertEqual(args[args.index(flag) + 1], "128")

    def test_cap_and_missing_or_inconsistent_timings(self):
        row = worker._metrics(completion(b" answer\n\n"), 3, 2, 0.1)
        self.assertEqual(row["finish_reason"], "length")
        self.assertEqual(row["answer"], " answer")
        with self.assertRaisesRegex(ValueError, "termination"):
            worker._metrics(completion(b"stopped early"), 3, 384, 0.1)
        with self.assertRaisesRegex(ValueError, "termination"):
            worker._metrics(completion(count=5), 3, 384, 0.1)
        with self.assertRaisesRegex(ValueError, "timing"):
            worker._metrics(CompletedProcess([], 0, b"", b""), 3, 384, 0.1)
