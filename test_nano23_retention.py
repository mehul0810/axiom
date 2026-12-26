"""Exercise retention accounting without loading a language model or real answers."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from evals import nano23_retention as check


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.tok = check.nano.Tokenizer()
        self.net = Mock()
        self.planner = Mock()
        self.planner.return_value.check.return_value.max_tokens = 384
        self.prompt = dict(id="rephrased-0", prompt="Sample request")

    def decide(self, item):
        return check.decide(None, self.net, self.tok, item, self.planner)

    def test_inference_has_no_key_and_cannot_substitute_an_inherited_answer(self):
        with self.assertRaises(ValueError):
            self.decide(dict(self.prompt, expected="leak"))
        self.net.propose.assert_not_called()
        self.net.propose.return_value = ("inherit", None)
        with patch.object(check.parent,"generate_counted") as generate:
            row = self.decide(self.prompt)
            generate.assert_not_called()
        self.net.propose.assert_called_once_with(self.prompt["prompt"])
        check.validate([self.prompt], [row])
        with self.assertRaises(ValueError):
            check.validate([self.prompt], [dict(row, after={})])
        self.net.propose.return_value = ("inherit", "unexpected")
        with self.assertRaises(ValueError):
            self.decide(self.prompt)

    def test_changed_routes_use_original_cap_and_protect_direct_answers(self):
        self.net.propose.return_value = ("program", "word "*500)
        with patch.object(check.parent,"generate_counted",return_value=("old",True,2,"header")) as generate:
            row = self.decide(self.prompt)
        self.assertEqual(generate.call_args.args[-1], 160)
        self.assertIs(generate.call_args.args[1], self.net.parent)
        self.assertEqual(row["after"]["generation_tokens"], 160)
        self.assertEqual(row["after"]["finish_reason"], "length")
        check.validate([self.prompt], [row])
        row["before"]["route"] = "instruction"
        with self.assertRaises(ValueError):
            check.validate([self.prompt], [row])

    def test_exact_and_transfer_keep_their_original_grading_rules(self):
        result = check.completion("ok ", False, 384, "writing")
        self.assertTrue(check.grade(dict(transfer=dict(grade="exact",expected="ok")), result, {}))
        self.assertFalse(check.grade(dict(expected="ok "), result, {}))
        result["finish_reason"] = "stop"
        self.assertTrue(check.grade(dict(expected="ok "), result, {}))
        self.assertFalse(check.grade(dict(expected="ok"), result, {}))

    def test_program_probes_are_required_and_source_specific(self):
        result = check.completion("source", True, 2, "program")
        case = dict(group="previous_dev", prompt="request", kind="program", expected="reference")
        probes = list(range(10))
        with patch.object(check.nano21_language, "executed", return_value=False) as earlier, \
                patch.object(check.nano22, "executed", return_value=True) as pilot:
            self.assertFalse(check.grade(case, result, {"request":probes}))
            earlier.assert_called_once_with("source", "reference", probes)
            self.assertTrue(check.grade(dict(case,group="pilot_dev",probes=probes), result, {}))
            pilot.assert_called_once_with("source", "reference", probes)
            with self.assertRaises(ValueError):
                check.grade(case, result, {"request":probes[:-1]})

    def test_freeze_once_recount_without_execution_and_reject_tampering(self):
        packet = [dict(id=f"retention-{i}", prompt="example", group="retention", expected="ok")
                  for i in range(3)]
        n = len(check.nano.prompt_ids(self.tok, "example", 384))
        rows = [dict(id=c["id"],route="inherit",prompt_tokens=n) for c in packet]
        for row, old, new in zip(rows[:2], ["ok","bad"], ["bad","ok"], strict=True):
            row.update(before=check.completion(old,True,2,"fallback"), route="reading",
                       after=check.completion(new,True,2,"reading"))
        with tempfile.TemporaryDirectory() as tmp:
            files = {k:Path(tmp)/k for k in ("PINS","FIRST","VERDICTS","REPORT")}
            with patch.multiple(check, **files, SIZES=dict(retention=3)), \
                    patch.object(check.controls, "CACHE", Path(tmp)), \
                    patch.object(check, "cases", return_value=packet), \
                    patch.object(check, "identity", return_value={"key":"fixed"}), \
                    patch.object(check.runner, "invoke", return_value=rows):
                check.collect()
                with self.assertRaises(FileExistsError):
                    check.collect()
                check.grade_once()
                with self.assertRaises(FileExistsError):
                    check.grade_once()
                with patch.object(check,"grade",side_effect=AssertionError("unexpected execution")):
                    result = check.read()
                self.assertEqual(result["groups"]["retention"],dict(total=3,rerouted=2,losses=1,gains=1))
                self.assertNotIn("example", check.REPORT.read_text())
                check.FIRST.write_text(json.dumps(rows[:-1]))
                with self.assertRaises(ValueError):
                    check.read()
