"""Matched benchmark integrity and offline packet checks."""
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from evals import public, public_repoqa, public_transfer, public_worker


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

    def test_optional_nano_keeps_all_raw_arms_and_checks_digest(self):
        expected = "a" * 64
        cases = public_transfer.cases()
        self.assertEqual(len(cases), 48)
        prompts = [dict(id=c["id"], prompt=c["prompt"]) for c in cases]

        def infer(model, inputs, nano=None):
            self.assertEqual(inputs, prompts)
            self.assertEqual(nano, expected if model == public_worker.NANO else None)
            rows = [dict(id=c["id"], answer=c["expected"] if c["grade"] == "exact"
                         else json.dumps(c["expected"]), finish_reason="stop") for c in cases]
            return dict(model=model, cases=rows, provenance=dict(weights=nano))

        with patch.object(public, "infer", side_effect=infer), patch("sys.stderr", io.StringIO()):
            report = public.compare(cases, transfer=True, nano=expected)
        self.assertEqual([m["model"] for m in report["models"]],
                         ["axiom65", "axiom156", "qwen35-4b", "axiom-nano-1.0"])
        self.assertEqual(report["protocol"], "axiom-nano-transfer-v1")
        self.assertEqual(report["packet_sha256"],
                         "0a12340f43f183f742aa5b177c920d713aaa4d5672b24e5dda45b61599682a5d")
        self.assertEqual([m["passed"] for m in report["models"]], [48] * 4)

    def test_wrong_nano_digest_refused(self):
        with TemporaryDirectory() as folder, patch.object(public_worker, "LOCAL", Path(folder)):
            path = Path(folder) / "nano/1.0/model.safetensors"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"data")
            self.assertEqual(public_worker.nano_weights(hashlib.sha256(b"data").hexdigest()), b"data")
            for digest in ("b" * 64, "", "not-a-sha"):
                with self.assertRaises(ValueError):
                    public_worker.nano_weights(digest)
            with self.assertRaises(ValueError):
                public_worker.run(public_worker.NANO, [])
            with self.assertRaises(ValueError):
                public_worker.run("axiom65", [], "a" * 64)

    def test_transfer_rejects_duplicate_keys_and_type_changes(self):
        case = dict(grade="json", expected={"x": [1], "y": True})
        self.assertTrue(public_transfer.grade(case, '{"y":true,"x":[1]}'))
        for answer in ('{"x":[1],"y":1}', '{"x":[1.0],"y":true}',
                       '{"x":[2],"x":[1],"y":true}', '{"x":[1],"y":true} extra', ""):
            self.assertFalse(public_transfer.grade(case, answer))
        with TemporaryDirectory() as folder:
            bad = Path(folder) / "packet.json"
            bad.write_text("[]")
            with patch.object(public_transfer, "PACKET", bad), self.assertRaises(ValueError):
                public_transfer.cases()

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
