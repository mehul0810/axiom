"""Matched benchmark integrity and offline packet checks."""
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from evals import public, public_repoqa, public_worker


class PublicTests(unittest.TestCase):
    def test_required_arms_and_identical_inputs(self):
        cases = [{"suite": "repoqa", "id": "question", "prompt": "Identify", "expected": "found"}]
        seen = []

        def infer(model, prompts):
            seen.append((model, prompts))
            row = dict(id="question", answer="found" if model == "axiom156" else "miss", finish_reason="stop")
            return dict(model=model, cases=[row])

        with patch.object(public, "infer", side_effect=infer), patch("sys.stderr", io.StringIO()):
            report = public.compare(cases)
        self.assertEqual([m for m, _ in seen], ["axiom65", "axiom156", "qwen35-4b"])
        for _, rows in seen:
            self.assertEqual(rows, [dict(id="question", prompt="Identify")])
        self.assertEqual([r["passed"] for r in report["models"]], [0, 1, 0])

    def test_worker_timeout_and_prompt_isolation(self):
        for count, timeout in ((21, 1200), (70, 1400)):
            prompts = [dict(id=str(i), prompt="test") for i in range(count)]
            with patch.object(public.subprocess, "run") as run:
                run.return_value.stdout = "{}"
                public.infer("qwen35-4b", prompts)
                self.assertEqual(run.call_args.args[0], [
                    sys.executable, "-IB", public_worker.__file__, "qwen35-4b"
                ])
                self.assertEqual(run.call_args.kwargs["timeout"], timeout)
                self.assertEqual(json.loads(run.call_args.kwargs["input"]), prompts)

    def test_unrecognized_worker_options_are_rejected(self):
        with patch.object(public, "infer") as worker, patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                public.main(["--check", "--weights", "a" * 64])
            worker.assert_not_called()

    def test_frozen_pilot_is_retained_in_expansion(self):
        if not (public.CACHE / public_repoqa.FILE).is_file():
            self.skipTest("Prepare public cache for local packet integrity checks")
        pilot = public.packet(public.CACHE)
        expanded = public.packet(public.CACHE, expanded=True)
        for row in pilot:
            self.assertIn(row, expanded)
        for cases, expected in (
            (pilot, "f11d3646db68a6cd43724853521e7218abcc2772e5c45ea63a5c4299531b74f0"),
            (expanded, "142829705629ce9090f39935ec955ddeef8a3f0cfee2a180b7ac9ed4b8cbcfda"),
        ):
            self.assertEqual(public.digest([dict(id=c["id"], prompt=c["prompt"]) for c in cases]), expected)

    def test_missing_arm_or_missing_response_fails(self):
        cases = [dict(suite="repoqa", id="a", prompt="what")]
        for result in (dict(model="axiom65", cases=[]), dict(model="qwen35-4b", cases=[dict(id="a")])):
            with patch.object(public, "infer", return_value=result), patch("sys.stderr", io.StringIO()):
                with self.assertRaises(ValueError):
                    public.compare(cases)

    def test_reject_wrong_model_and_corrupt_runtime(self):
        with self.assertRaises(ValueError):
            public_worker.run("chat", [])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bad"
            path.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                public_worker.verified(path, "0" * 64)
            with self.assertRaises(ValueError):
                public_repoqa._read(path.read_bytes())

    def test_repoqa_controls(self):
        if not (public.CACHE / public_repoqa.FILE).is_file():
            self.skipTest("Prepare the public RepoQA cache for live positive controls")
        rows = public_repoqa.cases(public.CACHE)
        self.assertEqual(len(rows), 3)
        for row in rows:
            name = row["expected"]
            self.assertIn("def " + name + "(", row["prompt"])
            self.assertTrue(public_repoqa.grade(row, name))
            self.assertFalse(public_repoqa.grade(row, name + "()"))

    def test_incomplete_packet_and_overwrite_refused(self):
        with patch.object(public_repoqa, "cases", return_value=[]), patch.object(public, "SUITES", {"repoqa": public_repoqa}):
            with self.assertRaises(ValueError):
                public.packet(Path("."))
        with TemporaryDirectory() as folder, patch.object(public, "packet", return_value=[]), \
                patch.object(public, "compare") as compare, patch("sys.stderr", io.StringIO()):
            path = Path(folder) / "saved"
            path.write_text("private")
            with self.assertRaises(SystemExit):
                public.main(["--output", str(path)])
            self.assertEqual(path.read_text(), "private")
            compare.assert_not_called()
