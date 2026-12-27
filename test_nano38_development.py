"""Synthetic first answers and pinned public aggregates. Never load weights or execute programs."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from evals import nano38_code_dev as code, nano38_development as dev
from evals.nano38_controls import BASE, KEY, digest, public, save
from test_nano35_development import _controls, _fixture
from test_nano36_code_dev import rows as coding_rows


class PairedDevelopment(TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.bind = self.stack.enter_context
        self.bind(redirect_stdout(StringIO()))
        self.root = Path(self.bind(TemporaryDirectory()))
        self.reference = dict(weights="3.7", parent="3.1")
        self.model = dict(weights="3.8", parent="3.7")
        self.pin = dict(**self.model, baseline="3.7", base="3.1")
        import model.nano38 as package
        runtime = SimpleNamespace(verify=lambda: self.pin, __file__=__file__, PIN=Path(__file__))
        self.bind(patch.object(package, "runtime", runtime, create=True))

    def test_previous_panels_and_reading_match_frozen_sources(self):
        cases = code.packet()
        self.assertEqual(tuple(cases), ("predicate", "composition", "conditional"))
        self.assertEqual(tuple(cases), code.RETAINED)
        prior, inputs = code.previous(cases)
        self.assertEqual(prior["candidate"], BASE)
        reading, reader = dev.previous()
        self.assertEqual(reading["scores"][BASE]["article"], 49)
        self.assertEqual(reader["identity"]["model"], inputs["identity"]["models"][BASE])
        altered = deepcopy(cases)
        altered["conditional"][0]["tests"] += " "
        self.assertRaises(ValueError, code.previous, altered)
        for module in (dev, code):
            with patch.object(module, "PRIOR", "f"*64), self.assertRaisesRegex(ValueError, "digest"):
                module.previous(*([cases] if module is code else []))

    def test_trunk_and_predecessor_are_distinct(self):
        self.assertEqual(dev.candidate(self.pin, self.reference), self.model)
        for field in ("baseline", "base", "parent"):
            with patch.dict(self.pin, {field:"different"}), self.assertRaisesRegex(ValueError, "baseline"):
                dev.candidate(self.pin, self.reference)

    def reading(self):
        rows = _controls()
        articles = [("article", f"Jade story {i}", "Jade") for i in range(128)]
        prompts = [q for _, q, _ in articles] + [r[k] for r in rows for k in dev.scorer.FIELDS if k in r]
        before, after = [_fixture(rows, k) for k in (dev.scorer.BASE, dev.scorer.KEY)]
        archive = dev.archive
        old = dev.scorer.compare(rows, articles, {dev.scorer.BASE: after, dev.scorer.KEY: before})
        prior = old["scores"][dev.scorer.BASE]
        self.bind(patch.object(archive, "baseline", return_value=(rows, articles, prompts, after, prior, "other")))
        self.bind(patch.multiple(archive, FIRST=self.root/"old-first", REPORT=self.root/"old-report"))
        self.bind(patch.multiple(dev, FIRST=self.root/"first", REPORT=self.root/"scores"))
        self.bind(patch.object(dev, "files", return_value={}))
        stamp = dict(model=self.reference, inputs=public.digest(prompts), files={})
        save(archive.FIRST, dict(identity=stamp, answers="d"*64))
        save(archive.REPORT, dict(first=digest(archive.FIRST), **archive.compare(rows, articles, after, before, prior)))
        self.bind(patch.object(dev, "PRIOR", digest(archive.REPORT)))

        def arm(name, key, queries, model, sha, cap=32):
            self.assertEqual(queries, [dict(prompt=p) for p in prompts])
            self.assertEqual((name, cap), ("development-"+key, 32))
            if key == BASE:
                self.assertEqual((sha, model), ("d"*64, self.reference))
            else:
                self.assertEqual(model, self.model)
                self.assertIn(sha, (None, "c"*64))
            return sha or "c"*64, [dict(answer=a, stopped=s, generation_tokens=t)
                                   for a, s, t in (before if key == BASE else after)]
        self.bind(patch.object(archive.controls, "arm", side_effect=arm))
        return self.bind(patch.object(dev.controls, "arm", side_effect=arm))

    def test_reading_recount_keeps_offsetting_losses_and_uses_only_sealed_inputs(self):
        arm = self.reading()
        result = dev.run(True)
        self.assertEqual(result["candidate"], KEY)
        self.assertEqual(result["changes"]["article"]["lost_indices"], [1])
        self.assertEqual(result["changes"]["pairs"]["losses"], 2)
        self.assertEqual(result["changes"]["missing"]["losses"], 1)
        self.assertEqual(result, dev.run())
        self.assertEqual(arm.call_count, 2)
        self.assertRaises(FileExistsError, dev.run, True)
        first = json.loads(dev.FIRST.read_text())
        first["answers"] = None
        dev.FIRST.write_text(json.dumps(first))
        self.assertRaises(ValueError, dev.run)
        self.assertEqual(arm.call_count, 2)

    def coding(self):
        cases = {k: coding_rows(k) for k in code.PANELS}
        old = code.archive
        self.bind(patch.object(code, "packet", return_value=cases))
        self.bind(patch.multiple(old, REPORT=self.root/"scores37", PIN=self.root/"first37", VERDICTS=self.root/"votes37"))
        self.bind(patch.multiple(code, REPORT=self.root/"scores", PIN=self.root/"first", VERDICTS=self.root/"votes"))
        self.bind(patch.object(code, "files", return_value={}))
        models = {BASE: self.reference, old.BASE: {}}
        stamp = dict(models=models, cap=96, context=2048, decoding="greedy", files={}, cases=public.digest(cases))
        save(old.PIN, dict(identity=stamp, runs=dict.fromkeys(old.MODELS, "b"*64)))
        self.before = {k: [dict(answer="def process(values): return [0]") for _ in group] for k, group in cases.items()}
        self.current = deepcopy(self.before)
        self.current["conditional"][0]["answer"] = ""
        self.current["conditional"][2]["answer"] = "def process(values): return [1]"
        prior, batches = {}, {}
        for name, group in cases.items():
            by_style = {}
            for i, style in enumerate(code.STYLES):
                verdicts = {r["id"]: "passed" if j == 0 else "failed" for j, r in enumerate(group[i::2])}
                by_style[style] = dict(positive_controls=24, decisions={k:dict(verdicts) for k in old.MODELS})
            batches[name] = by_style
            prior[name] = old.summarize(group, dict.fromkeys(old.MODELS, self.before[name]), by_style)
        save(old.VERDICTS, dict(first=digest(old.PIN), batches=batches))
        save(old.REPORT, dict(baseline=old.BASE, candidate=BASE, first=digest(old.PIN),
                              verdicts=digest(old.VERDICTS), **prior))
        self.bind(patch.object(code, "PRIOR", digest(old.REPORT)))

        def respond(module, packet, names, key, model, sha):
            self.assertEqual(names, code.PANELS)
            self.assertEqual(packet, cases)
            if key == BASE:
                self.assertEqual((module, model, sha), (old.controls, self.reference, "b"*64))
                return sha, self.before
            self.assertEqual((module, model), (code.controls, self.model))
            self.assertIn(sha, (None, "c"*64))
            return "c"*64, self.current
        self.respond = self.bind(patch.object(old, "responses", side_effect=respond))
        self.grade = self.bind(patch.object(code.grader, "grade_code", return_value=dict(positive_controls=24)))
        self.execute = self.bind(patch.object(code.grader, "execute", return_value=True))

    def test_python_reuse_changed_answers_and_pair_losses(self):
        self.coding()
        code.read(True)
        self.grade.assert_not_called()
        result = code.assess(True)
        self.assertEqual((result["reused"], result["graded"]), (142, 2))
        self.assertEqual(result["conditional"]["scores"]["both"]["lost_ids"], ["conditional-0-specification"])
        self.assertEqual(result["conditional"]["scores"]["overall"]["counts"], {BASE:2, KEY:2})
        self.assertEqual(result, code.assess())
        self.execute.assert_called_once()
        self.grade.assert_called_once()
        self.assertRaises(FileExistsError, code.assess, True)
        self.assertRaises(FileExistsError, code.read, True)
        for p in (code.PIN, code.REPORT):
            self.assertNotIn("def process", p.read_text())
        code.VERDICTS.write_text("{}")
        self.assertRaises(ValueError, code.assess)

    def test_missing_sha_never_restarts_inference_and_swapped_reuse_fails(self):
        self.coding()
        code.read(True)
        self.respond.reset_mock()
        original = code.PIN.read_text()
        invalid = json.loads(original)
        invalid["runs"][KEY] = None
        code.PIN.write_text(json.dumps(invalid))
        self.assertRaises(ValueError, code.assess, True)
        self.respond.assert_not_called()
        code.PIN.write_text(original)
        code.assess(True)
        saved = json.loads(code.VERDICTS.read_text())
        votes = saved["batches"]["predicate"]["email"]["decisions"][KEY]
        votes["predicate-0-email"], votes["predicate-1-email"] = "failed", "passed"
        code.VERDICTS.write_text(json.dumps(saved))
        with patch.object(code, "REPORT", self.root/"swapped"), self.assertRaisesRegex(ValueError, "unchanged"):
            code.assess(True)
        self.execute.assert_called_once()
