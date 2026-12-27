"""Synthetic split, evidence and execution-boundary tests. No model or submission runs."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from evals import nano36_code_dev as dev


def rows(name):
    return [dict(id=f"{name}-{i}-{style}", suite="code", style=style,
                 prompt=f"Python request {name} {i} {style}", expected=f"{name} source {i}",
                 tests=f"{name} assertions {i}") for i in range(24) for style in dev.STYLES]


def decisions(cases, key):
    # Equal headline counts can mask losses. Only the baseline solves a complete pair.
    winning = 0 if key == dev.BASE else 1 if cases[0]["style"] == "specification" else 2
    return {row["id"]: "passed" if i == winning else "failed" for i, row in enumerate(cases)}


class CodingDevelopment(TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.old, self.new = rows("old"), rows("new")
        self.stack.enter_context(patch.object(dev.old, "packet", return_value=self.old))
        self.stack.enter_context(patch.object(dev.coding, "development_cases", return_value=self.new))

    def test_enforces_pairs_and_split(self):
        self.assertEqual(dev.packet(), dict(predicate=self.old, composition=self.new))
        for replacement in (self.old[0], self.new[2], dict(self.new[0], style="email"),
                            dict(self.new[0], tests=self.new[2]["tests"])):
            with patch.object(dev.coding, "development_cases", return_value=[replacement]+self.new[1:]):
                with self.assertRaises(ValueError):
                    dev.packet()

    def test_rejects_mismatched_35_identity_before_opening_answers(self):
        path = Path(self.stack.enter_context(TemporaryDirectory()))
        report, first = path/"report", path/"first"
        first.write_text(json.dumps(dict(identity={"old": True})))
        report.write_text(json.dumps(dict(first=dev.digest(first))))
        with (patch.multiple(dev.old, REPORT=report, PIN=first), patch.object(dev, "PRIOR", dev.digest(report)),
              patch.object(dev.old, "identity", return_value={}), patch.object(dev.old, "responses") as answers,
              self.assertRaisesRegex(ValueError, "3.5 development")):
            dev.previous(self.old)
        answers.assert_not_called()

    def _fixture(self):
        enter = self.stack.enter_context
        path = Path(enter(TemporaryDirectory()))
        enter(redirect_stdout(StringIO()))
        enter(patch.multiple(dev, PIN=path/"first.json", REPORT=path/"scores.json", VERDICTS=path/"votes.json"))
        self.models = {k: {"weights": k, "parent": dev.BASE if k == dev.KEY else "older"} for k in dev.MODELS}
        enter(patch.object(dev, "identity", return_value={"models": self.models}))
        self.prior = {s: decisions(self.old[i::2], dev.BASE) for i, s in enumerate(dev.STYLES)}
        stored = [dict(answer="def process(values): return [0]") for _ in self.old]
        enter(patch.object(dev, "previous", return_value=(stored, self.prior)))
        self.arm = enter(patch.object(dev.controls, "arm", side_effect=self._arm))
        self.grade = enter(patch.object(dev.grader, "grade_code", side_effect=self._grade))

    def _arm(self, name, key, packet, identity, sha, cap):
        self.assertEqual((name, identity, cap), ("coding-dev-"+key, self.models[key], 96))
        prompts = self.new if key == dev.BASE else self.old + self.new
        self.assertEqual(packet, [dict(prompt=r["prompt"]) for r in prompts])
        checksum = dev.public.digest(packet)
        self.assertIn(sha, (None, checksum))
        tok = dev.old.worker.nano.Tokenizer()
        return checksum, [dict(answer="def process(values): return []",
                               prompt_tokens=len(dev.old.worker.nano.prompt_ids(tok, q["prompt"], cap)))
                          for q in packet]

    def _grade(self, group, models):
        self.assertEqual(set(models), {dev.KEY} if group[0] in self.old else set(dev.MODELS))
        for outputs in models.values():
            self.assertEqual([row["answer"] for row in outputs], ["def process(values): return []"]*24)
        return dict(positive_controls=24, decisions={k: decisions(group, k) for k in models})

    def test_recount_uses_seals_and_identifies_each_loss(self):
        self._fixture()
        dev.read(collect=True)
        self.grade.assert_not_called()
        self.assertEqual(self.arm.call_count, 2)
        self.arm.reset_mock()
        result = dev.assess(grade=True)
        self.assertEqual(self.grade.call_count, 4)
        for name, panel in (("predicate", "old"), ("composition", "new")):
            scores = result[name]["scores"]
            self.assertEqual(scores["both"]["lost_ids"], [panel+"-0-specification"])
            self.assertEqual(scores["both"]["counts"], {dev.BASE: 1, dev.KEY: 0})
            self.assertEqual(scores["overall"]["gained_ids"], [panel+"-1-specification", panel+"-2-email"])
            self.assertEqual(scores["overall"]["losses"], 2)
        for path in (dev.PIN, dev.REPORT):
            self.assertNotIn("def process", path.read_text())
            self.assertNotIn("Python request", path.read_text())
        self.grade.reset_mock()
        self.assertEqual(dev.assess(), result)
        self.assertTrue(all(c.args[4] for c in self.arm.call_args_list))
        with self.assertRaises(FileExistsError):
            dev.read(collect=True)
        with self.assertRaises(FileExistsError):
            dev.assess(grade=True)
        for path in (dev.VERDICTS, dev.PIN):
            original = path.read_bytes()
            path.write_text("{}")
            with self.assertRaises(ValueError):
                dev.assess()
            path.write_bytes(original)
        self.grade.assert_not_called()

    def test_missing_digest_cannot_trigger_generation(self):
        self._fixture()
        dev.read(collect=True)
        pin = json.loads(dev.PIN.read_text())
        pin["runs"][dev.BASE] = None
        dev.PIN.write_text(json.dumps(pin))
        self.arm.reset_mock()
        with self.assertRaisesRegex(ValueError, "first-response digest"):
            dev.assess(grade=True)
        self.arm.assert_not_called()
        self.grade.assert_not_called()

    def test_preexisting_verdict_must_match_original_baseline(self):
        self._fixture()
        dev.read(collect=True)
        dev.assess(grade=True)
        votes = json.loads(dev.VERDICTS.read_text())
        decisions = votes["batches"]["predicate"]["email"]["decisions"][dev.BASE]
        decisions["old-0-email"], decisions["old-1-email"] = "failed", "passed"
        dev.VERDICTS.write_text(json.dumps(votes))
        self.grade.reset_mock()
        with patch.object(dev, "REPORT", dev.REPORT.with_name("other.json")), self.assertRaises(ValueError):
            dev.assess(grade=True)
        self.grade.assert_not_called()
