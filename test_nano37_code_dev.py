"""Check the three-panel protocol without loading weights or running generated Python."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from evals import nano37_code_dev as dev
from test_nano36_code_dev import rows


class Development(TestCase):
    def test_public_controls_and_disjoint_pairs(self):
        packet = dev.packet()
        self.assertEqual(tuple(packet), dev.PANELS)
        report, first = dev.previous(packet)
        self.assertEqual(report["candidate"], dev.BASE)
        self.assertEqual(set(first["runs"]), set(dev.old.MODELS))
        altered = list(reversed(packet["predicate"]))
        with self.assertRaisesRegex(ValueError, "3.6 coding"):
            dev.previous(dict(packet, predicate=altered))
        a = packet["conditional"][0]
        for row in (packet["composition"][0], dict(a, style="email"), dict(a, expected="other"),
                    dict(a, tests="other"), dict(a, id=packet["predicate"][0]["id"])):
            bad = [row]+packet["conditional"][1:]
            with patch.object(dev.coding, "development_cases", return_value=bad), self.assertRaises(ValueError):
                dev.packet()

    def test_distinguish_baseline_from_actual_trunk(self):
        from model.nano31 import runtime as trunk
        from model.nano37 import runtime
        cases = dev.packet()
        baseline = dev.previous(cases)[1]["identity"]["models"][dev.BASE]
        candidate = dict(baseline=baseline["weights"], parent="trunk", weights="new")
        with (patch.object(runtime, "verify", return_value=candidate),
              patch.object(trunk, "verify", return_value={"weights": "trunk"}),
              patch.object(dev, "files", return_value={})):
            self.assertEqual(dev.identity(cases)["models"], {
                dev.BASE: baseline, dev.KEY: dict(weights="new", parent="trunk")})
            for bad in (dict(candidate, parent=baseline["weights"]), dict(candidate, baseline="trunk")):
                with patch.object(runtime, "verify", return_value=bad):
                    self.assertRaisesRegex(ValueError, "baseline or language trunk", dev.identity, cases)

    def fixture(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        enter = stack.enter_context
        root = Path(enter(TemporaryDirectory()))
        enter(redirect_stdout(StringIO()))
        self.groups = {k: rows(k) for k in dev.PANELS}
        self.models = {dev.BASE: {"weights": "3.6", "parent": "3.5"},
                       dev.KEY: {"weights": "3.7", "parent": "3.1"}}
        self.old = {k: self.groups[k] for k in dev.ARCHIVE}
        self.tokenizer = dev.controls.worker.nano.Tokenizer()
        enter(patch.object(dev.old, "packet", return_value=self.old))
        enter(patch.object(dev.coding, "development_cases", return_value=self.groups["conditional"]))
        enter(patch.multiple(dev, PIN=root/"first", REPORT=root/"report", VERDICTS=root/"votes"))
        enter(patch.multiple(dev.old, PIN=root/"first36", REPORT=root/"report36", VERDICTS=root/"votes36"))
        enter(patch.object(dev, "identity", return_value={"models": self.models}))
        self.archived = enter(patch.object(dev.old.controls, "arm", side_effect=self.original))
        self.arms = enter(patch.object(dev.controls, "arm", side_effect=self.collect))
        self.grading = enter(patch.object(dev.grader, "grade_code", side_effect=self.grade))
        identity = dict(models={dev.BASE: self.models[dev.BASE], dev.old.BASE: {}},
                        cap=96, context=2048, decoding="greedy", files={}, cases=dev.public.digest(self.old))
        dev.save(dev.old.PIN, dict(identity=identity, runs=dict.fromkeys(dev.old.MODELS, "a"*64)))
        seal = dev.digest(dev.old.PIN)
        batches = {k: {s: dict(positive_controls=24, decisions={
                        dev.BASE: self.votes(items[i::2], dev.BASE), dev.old.BASE: {}})
                       for i, s in enumerate(dev.STYLES)} for k, items in self.old.items()}
        dev.save(dev.old.VERDICTS, dict(first=seal, batches=batches))
        dev.save(dev.old.REPORT, dict(baseline=dev.old.BASE, candidate=dev.BASE, first=seal,
                                      verdicts=dev.digest(dev.old.VERDICTS)))
        enter(patch.object(dev, "PRIOR", dev.digest(dev.old.REPORT)))

    def votes(self, cases, key):
        # Equal totals conceal a lost complete pair.
        winner = 0 if key == dev.BASE else 1 if cases[0]["style"] == "email" else 2
        return {r["id"]: "passed" if i == winner else "failed" for i, r in enumerate(cases)}

    def respond(self, names, prompts):
        self.assertEqual(prompts, [dict(prompt=r["prompt"]) for name in names for r in self.groups[name]])
        return [dict(answer="def process(values): return [0]",
                     prompt_tokens=len(dev.controls.worker.nano.prompt_ids(self.tokenizer, p["prompt"], 96)))
                for p in prompts]

    def original(self, name, key, prompts, model, sha, cap):
        self.assertEqual((key, model, sha, cap), (dev.BASE, self.models[dev.BASE], "a"*64, 96))
        self.assertEqual(name, "coding-dev-"+key)
        return sha, self.respond(dev.ARCHIVE, prompts)

    def collect(self, name, key, prompts, model, sha, cap):
        self.assertEqual((name, model, cap), ("coding-dev-"+key, self.models[key], 96))
        digest = dev.public.digest(prompts)
        self.assertIn(sha, (None, digest))
        return digest, self.respond(("conditional",) if key == dev.BASE else dev.PANELS, prompts)

    def grade(self, cases, models):
        expected = set(dev.MODELS) if cases[0] in self.groups["conditional"] else {dev.KEY}
        self.assertEqual(set(models), expected)
        self.assertEqual(len(cases), 24)
        return dict(positive_controls=24, decisions={k: self.votes(cases, k) for k in models})

    def test_sealed_controls_preserve_individual_losses_and_counts(self):
        self.fixture()
        dev.read(True)
        self.grading.assert_not_called()
        self.assertEqual([len(c.args[2]) for c in self.arms.call_args_list], [48, 144])
        self.arms.reset_mock()
        report = dev.assess(True)
        self.assertEqual(self.grading.call_count, 6)
        for name in dev.PANELS:
            row = report[name]
            self.assertEqual(row["positive_controls"], 48)
            self.assertEqual(row["scores"]["overall"]["counts"], {k: 2 for k in dev.MODELS})
            self.assertEqual(row["scores"]["both"]["counts"], {dev.BASE: 1, dev.KEY: 0})
            self.assertEqual(row["scores"]["both"]["lost_ids"], [name+"-0-specification"])
            self.assertEqual(row["scores"]["overall"]["gained_ids"],
                             [name+"-1-email", name+"-2-specification"])
        for path in (dev.PIN, dev.REPORT):
            self.assertNotIn("Python request", path.read_text())
            self.assertNotIn("def process", path.read_text())
        self.grading.reset_mock()
        self.assertEqual(dev.assess(), report)
        self.assertTrue(all(c.args[4] for c in self.arms.call_args_list))
        self.assertRaises(FileExistsError, dev.read, True)
        self.assertRaises(FileExistsError, dev.assess, True)
        dev.VERDICTS.write_text("{}")
        self.assertRaises(ValueError, dev.assess)
        self.grading.assert_not_called()

    def test_incomplete_seals_cannot_trigger_generation(self):
        self.fixture()
        dev.read(True)
        self.arms.reset_mock()
        self.archived.reset_mock()
        pin = json.loads(dev.PIN.read_text())
        for invalid in (None, "", "g"*64):
            pin["runs"][dev.KEY] = invalid
            dev.PIN.write_text(json.dumps(pin))
            self.assertRaisesRegex(ValueError, "first-response digest", dev.assess, True)
        self.arms.assert_not_called()
        self.archived.assert_not_called()
        self.grading.assert_not_called()

    def test_reject_swapped_36_verdicts_in_either_reused_panel(self):
        self.fixture()
        dev.read(True)
        dev.assess(True)
        original = dev.VERDICTS.read_bytes()
        self.grading.reset_mock()
        for name in dev.ARCHIVE:
            votes = json.loads(original)
            prior = votes["batches"][name]["email"]["decisions"][dev.BASE]
            prior[name+"-0-email"], prior[name+"-1-email"] = "failed", "passed"
            dev.VERDICTS.write_text(json.dumps(votes))
            with patch.object(dev, "REPORT", dev.REPORT.with_name("other")):
                self.assertRaisesRegex(ValueError, "Changed coding evidence", dev.assess, True)
        self.grading.assert_not_called()

    def test_refuse_modified_prior_evidence_before_grading(self):
        self.fixture()
        dev.old.VERDICTS.write_text("{}")
        self.assertRaises(ValueError, dev.read, True)
        self.arms.assert_not_called()
        self.grading.assert_not_called()
