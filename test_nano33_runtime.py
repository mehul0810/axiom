"""Test trusted checkpoint loading and diagnostic boundaries without Metal."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch, Mock
import json

from evals import nano33_diagnostic as audit
from model.nano33 import __main__ as cli, runtime


class CandidateTests(TestCase):
    def test_bad_limits_and_missing_files(self):
        for n in ("0", "385"):
            with self.subTest(n=n), patch.object(runtime, "verify") as verify, redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as failure:
                    cli.main(["--check", "--max-tokens", n])
                self.assertEqual(failure.exception.code, 2)
                verify.assert_not_called()
        with patch.object(runtime, "verify", side_effect=FileNotFoundError), redirect_stderr(StringIO()) as err:
            with self.assertRaises(SystemExit):
                cli.main(["--check"])
            self.assertIn("Missing local Nano files", err.getvalue())

    def test_reject_changed_or_truncated_weights(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            model = path/"model.safetensors"
            model.write_bytes(b"abc")
            pin = path/"record.json"
            fit = dict(weights=runtime.digest(model), bytes=3, identity={}, verified=dict(counts={}))
            pin.write_text(json.dumps(fit))
            parent = Mock()
            parent.verify.return_value = dict(weights="parent", support="support", checkpoint_bytes=10)
            parent.parent.verify.return_value = dict(checkpoint_bytes=6, shared_bytes=30)
            with (patch.object(runtime.train, "parent", parent), patch.object(runtime, "MODEL", model),
                  patch.object(runtime.train, "PIN", pin), patch.object(runtime.train, "FIT", path),
                  patch.object(runtime.train, "identity", return_value={}),
                  patch.object(runtime.prepare, "files", return_value={})):
                self.assertEqual(runtime.identity()["shared_bytes"], 46)
                for replacement in (b"abd", b"ab"):
                    model.write_bytes(replacement)
                    with self.assertRaises(ValueError):
                        runtime.identity()

    def test_position_alone_is_not_a_decoded_answer(self):
        tok = audit.nano.Tokenizer()
        question = "There is a blue cap. What color is the cap?"
        source = audit.answer_start(tok, question, "blue")
        rows = [dict(prompt=question, expected="blue")]
        texts = {audit.study.BASE: [dict(answer="red")], audit.study.KEY: [dict(answer="blue cap")]}
        planner = Mock()
        planner.return_value.check.return_value.max_tokens = 32
        with patch.object(audit, "inspect_source", return_value=(source, False, True, -1)):
            result = audit.measure(None, None, tok, planner, rows, texts)
        self.assertEqual(result["correct_source_failed_answer"], 1)
        self.assertEqual(result["correct_source_different_token_protected"], 1)
        self.assertEqual(result["candidate"], 0)
        with self.assertRaises(ValueError):
            audit.answer_start(tok, "A blue cap and a blue scarf.", "blue")

    def test_label_overlap_excludes_rehearsal_and_distractors(self):
        groups = [[("scene", "red or blue", "red", "blue")], [("prior", "yellow", None, None)]]
        words = ["Red", "blue", "yellow"]
        labels = [dict(expected=w) for w in words]
        texts = {audit.study.BASE: [dict(answer="red") for _ in words],
                 audit.study.KEY: [dict(answer=w) for w in words]}
        split = audit.label_overlap(groups, labels, texts)
        self.assertEqual(split["unique_labels"], 1)
        self.assertEqual(split["seen"]["gains"], 1)
        self.assertEqual(split["new"]["gains"], 2)

    def test_instruction_collapse_counts_even_rejected_answers(self):
        rows = [{"style": s} for s in audit.tasks.STYLES for _ in range(24)]
        texts = [{"answer": "No code"} for _ in rows]
        arms = {audit.tasks.KEY: texts, audit.tasks.BASE: [*texts[:-1], {"answer": ""}]}
        packet = {"fresh": (rows, arms)}
        report = Mock()
        report.read_text.return_value = json.dumps({"code_status": {audit.tasks.KEY: {"rejected": 48}}})
        with (patch.object(audit.tasks, "read", return_value=packet),
              patch.object(audit.tasks, "REPORT", report)):
            data = audit.exercise_patterns()
            self.assertEqual(data["changes"]["fresh"], 1)
            self.assertEqual(data["styles"]["email"], {"unique": 1, "admitted": 0})
            rows[0]["style"] = "email"
            with self.assertRaises(ValueError):
                audit.exercise_patterns()
