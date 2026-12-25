"""Exercise both labelled arms with the real benchmark coordinator and no model or GPU."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evals.workflow_cases import Case
from tuning import adapters, comparison, plans


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tools = contextlib.ExitStack()
        self.addCleanup(tools.close)
        root = Path(tools.enter_context(tempfile.TemporaryDirectory())).resolve()
        tools.enter_context(contextlib.redirect_stdout(io.StringIO()))
        tools.enter_context(patch.object(adapters, "STORAGE", root))
        tools.enter_context(patch.object(comparison.workflows, "run_batch", self.fake_batch))
        self.model, self.spec = comparison.get_model(adapters.BASES["reasoning"], capability="chat")
        self.adapter = adapters.location("trial", "reasoning")
        self.adapter.mkdir(parents=True)
        (self.adapter / adapters.WEIGHTS).write_bytes(b"fixture")
        self.digest = hashlib.sha256(b"fixture").hexdigest()
        (self.adapter / "training.json").write_text(json.dumps(dict(
            base=self.model, domain="reasoning", revision=self.spec["revision"], weights_sha256=self.digest)))
        (self.adapter / "adapter_config.json").write_text(json.dumps(adapters.recipe("reasoning")))
        self.output = root / "evaluation.json"
        self.calls = []
        self.cases = [Case(f"family_{i//100}_{i:03}", "reasoning", f"Question {i}?", str(i))
                      for i in range(200)]

    def fake_batch(self, cases, args, key, purpose, previous=None, *, domain):
        self.assertEqual((key, purpose, previous), (self.model, "chat", None))
        self.assertEqual((args.assist, args.thinking, args.max_tokens), (True, "off", 384))
        self.calls.append((args.domain_bases, args.adapters, domain))
        batch = dict(model=key, revision=self.spec["revision"], repository=self.spec["repo"],
                     count=len(cases), context=4096, retry=False, max_tokens=384, device="gpu",
                     prefill_step_size=128)
        if domain:
            batch.update(adapter=domain, weights_sha256=self.digest)
        rows = []
        for i, case in enumerate(cases):
            passed = i >= 98 if domain else i < 100
            rows.append(dict(id=case.id, category=case.category, model=key, adapter=domain,
                             prompt_tokens=80, generated_tokens=5, inference_s=0.5, mlx_peak_bytes=40,
                             finish="stop", thinking=False, status="pass" if passed else "fail",
                             answer=case.expected if passed else "wrong"))
        return batch, rows

    def evaluate(self):
        return comparison.evaluate("trial", self.cases, self.output)

    def compare(self):
        return comparison.compare("trial", self.cases, self.output)

    def test_paired_run_and_regrade_without_inference(self):
        metrics = self.evaluate()
        self.assertEqual(self.compare(), metrics)
        self.assertEqual(self.calls, [(True, None, None), (False, "trial", "reasoning")])
        self.assertEqual(self.output.stat().st_mode & 0o777, 0o600)
        self.assertEqual((metrics["gains"], metrics["losses"], metrics["delta"]), (100, 98, 2))
        self.assertEqual(metrics["families"]["family_0"],
                         dict(total=100, base=100, adapter=2, gains=0, losses=98))
        self.assertEqual(metrics["adapter"], dict(first_pass=102, final_pass=102, prompt_tokens=16000,
                                                 generated_tokens=1000, peak_mlx_bytes=40, inference_s=100.0))
        with self.assertRaises(ValueError):
            self.evaluate()
        self.assertEqual(len(self.calls), 2)

    def test_plans_require_matched_tokens_replay_and_compatible_adapter(self):
        path = self.adapter / "training.json"
        record = json.loads(path.read_text())
        record.update(config=dict(profile=plans.PROFILE))
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "different training profile"):
            self.evaluate()
        record.update(profile=plans.PROFILE)
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "different training profile"):
            self.evaluate()

        cases = [Case(c.id, "reasoning", f"Item {chr(97+i//26)}{chr(97+i%26)} at 23:59 plus 2", "00:01")
                 for i, c in enumerate(self.cases)]

        def extract(*args, **kwargs):
            batch, rows = self.fake_batch(*args, **kwargs)
            for row in rows:
                passed = row["status"] == "pass"
                row.update(plan="clock 23:59 +2" if passed else "invalid",
                           answer="00:01" if passed else "", prompt_sha256="a" * 64)
            return batch, rows

        with patch.object(comparison.workflows, "run_batch", extract):
            result = comparison.evaluate("trial", cases, self.output, profile=plans.PROFILE)
        self.assertEqual(result["adapter"]["rejected_plans"], 98)
        original = self.output.read_text()
        for change in ("prompt_tokens", "prompt_sha256", "plan"):
            report = json.loads(original)
            a, b = report["adapter"]["cases"][:2]
            if change == "prompt_tokens":
                a[change] += 1
                b[change] -= 1
            elif change == "prompt_sha256":
                a[change] = "b" * 64
            else:
                a[change] = "clock 23:59 +2"
            self.output.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "prompts differ|recorded plan"):
                comparison.compare("trial", cases, self.output, profile=plans.PROFILE)

    def test_reject_stale_or_incomplete_evidence(self):
        self.evaluate()
        text = self.output.read_text()
        for modify in (
            lambda r: r["base"]["cases"].pop(),
            lambda r: r["base"]["cases"][1].update(answer="changed"),
            lambda r: r["base"]["cases"][1].update(status="error"),
            lambda r: r["base"]["cases"][1].update(generated_tokens=500),
            lambda r: r["base"]["batches"][0].update(revision="old"),
            lambda r: r["adapter"]["batches"][0].update(prefill_step_size=2048),
            lambda r: r["adapter"]["batches"][0].update(weights_sha256="stale"),
            lambda r: r["adapter"].update(guidance_sha256="different"),
            lambda r: r["summary"].update(gains=0),
        ):
            report = json.loads(text)
            modify(report)
            self.output.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                self.compare()
        self.output.write_text(text)
        with self.assertRaises(ValueError):
            comparison.compare("trial", self.cases[::-1], self.output)
        (self.adapter / adapters.WEIGHTS).write_bytes(b"replaced")
        with self.assertRaises(ValueError):
            self.compare()

    def test_preflight_and_atomic_output(self):
        with self.assertRaises(ValueError):
            comparison.evaluate("trial", self.cases[:-1], self.output)
        with self.assertRaises(ValueError):
            comparison.evaluate("trial", self.cases[:-1] + self.cases[:1], self.output)
        self.output.symlink_to(self.output.parent / "missing")
        with self.assertRaises(ValueError):
            self.evaluate()
        self.assertFalse(self.calls)
        self.output.unlink()
        with patch.object(comparison.os, "link", side_effect=FileExistsError):
            with self.assertRaises(FileExistsError):
                self.evaluate()
        self.assertEqual(list(self.output.parent.iterdir()), [self.adapter.parent])

    def test_base_error_stops_before_adapter(self):
        def incomplete(*args, **kwargs):
            batch, rows = self.fake_batch(*args, **kwargs)
            rows[-1].update(status="error")
            return batch, rows

        with patch.object(comparison.workflows, "run_batch", incomplete):
            with self.assertRaisesRegex(ValueError, "Incomplete base"):
                self.evaluate()
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(self.output.exists())

    def test_failed_batch_does_not_publish(self):
        with patch.object(comparison.workflows, "run_batch", side_effect=RuntimeError("interrupted")):
            with self.assertRaises(RuntimeError):
                self.evaluate()
        self.assertFalse(self.output.exists())
