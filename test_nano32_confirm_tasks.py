"""3.2r exercise integrity with synthetic answers, mocked workers and no execution."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evals import nano32_confirm_tasks as tasks
from evals.nano32_confirm_tasks import BASE, KEY, MODELS, initial
from model import nano32
from model.nano32 import recovery_data


def responses():
    return [dict(index=i, prompt_tokens=2, answer="", generation_tokens=1, stopped=True)
            for i in range(48)]


def rejected(rows):
    return {r["id"]: "rejected" for r in rows if r["suite"] == "code"}


class Confirmation(unittest.TestCase):
    def test_reject_labels_prior_candidate_and_missing_rows_before_generation(self):
        prompts = ["question"]*48
        for key, packet in ((initial.KEY, prompts), (KEY, prompts[:-1]), (KEY, tasks.packet())):
            with self.assertRaises(ValueError):
                tasks.generate(key, packet)
        with patch.object(tasks.prior, "generate", return_value="peer") as delegate:
            for key in MODELS:
                if key != KEY:
                    self.assertEqual(tasks.generate(key, prompts), "peer")
                    delegate.assert_called_with(key, prompts)

    def test_reject_reused_prompt_and_changed_reference(self):
        first = initial.packet()
        for field, bad in (("prompt", first[0]["prompt"]), ("style", "email"), ("tests", "assert False")):
            rows = tasks.code.held()
            rows[0][field] = bad
            with patch.object(tasks.code, "held", return_value=rows):
                with self.assertRaisesRegex(ValueError, "Changed controls"):
                    tasks.packet()

    def test_reject_swapped_candidate_in_votes(self):
        data = {"30": ([], {BASE: [], KEY: []})}
        with self.assertRaisesRegex(ValueError, "Wrong confirmation decoder"):
            tasks.scores(data, {"30": dict(decisions={initial.KEY: {}})}, {})

    def test_changed_admission_fails_before_loading_a_decoder(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"admission.json"
            path.write_text(json.dumps(dict(sources=recovery_data.sources(), held="changed")))
            with (patch.object(recovery_data, "PIN", path),
                  patch.object(nano32, "conservative", SimpleNamespace(), create=True),
                  patch.object(tasks.prior, "identity") as identity):
                with self.assertRaisesRegex(ValueError, "after admission"):
                    tasks.identity()
                identity.assert_not_called()

    def test_separate_actual_seals_and_legacy_scoring_slots(self):
        fresh = tasks.packet()
        older, newer = tasks.old.packet(), tasks.prior.packet()
        variants = tasks.wording.variants()
        history = ((newer, {BASE: responses()}), (older, {BASE: responses()}))
        diagnostic = variants, {BASE: responses()}
        previous = {"30": rejected(older), "31": rejected(newer), "31_extra": rejected(newer)}
        for mode, cases in variants.items():
            previous[mode] = rejected(cases)
            previous[mode+"_extra"] = rejected(cases)
        models = {k: dict(weights="synthetic-" + k) for k in MODELS}
        stamp = dict(**tasks.LABELS, models=models)
        asked, graded = [], []

        def worker(args, **kwargs):
            key, prompts = args[-1], json.loads(kwargs["input"])
            asked.append((key, prompts))
            rows = responses()
            if key == KEY and prompts == [r["prompt"] for r in fresh]:
                for i in (0, 1, 24):
                    rows[i]["answer"] = "def process(values): return values"
            arm = dict(key=key, info=models[key], rows=rows)
            return SimpleNamespace(stdout=json.dumps(arm))

        def grade(cases, arms):
            graded.append((cases, set(arms)))
            decisions = {}
            for k, answers in arms.items():
                decisions[k] = {c["id"]: "passed" if a["answer"] else "rejected"
                                for c, a in zip(cases, answers, strict=True) if c["suite"] == "code"}
            return dict(positive_controls=24, decisions=decisions)

        with TemporaryDirectory() as folder, redirect_stdout(StringIO()) as log:
            root = Path(folder)
            with (patch.multiple(tasks, RUN=root, REPORT=root/"report", PIN=root/"pin", VERDICTS=root/"votes"),
                  patch.object(tasks, "identity", return_value=stamp),
                  patch.object(tasks.prior, "read", return_value=history),
                  patch.object(tasks.wording, "read", return_value=diagnostic),
                  patch.object(initial, "historical_votes", return_value=previous),
                  patch.object(tasks.subprocess, "run", side_effect=worker),
                  patch.object(tasks.old, "grade_code", side_effect=grade)):
                tasks.read(collect=True)
                with self.assertRaises(FileExistsError):
                    tasks.read(collect=True)
                report = tasks.assess(grade=True)
                self.assertEqual(tasks.assess(), report)
                with self.assertRaises(FileExistsError):
                    tasks.assess(grade=True)
                expected = [(KEY, [r["prompt"] for r in rows]) for rows in
                            (older, newer, [r for rows in variants.values() for r in rows])]
                expected.extend((k, [r["prompt"] for r in fresh]) for k in MODELS)
                self.assertEqual(asked, expected)
                self.assertEqual(len(graded), 9)
                self.assertEqual(sum(set(MODELS) == k for _, k in graded), 2)
                self.assertEqual(sum({KEY} == k for _, k in graded), 7)
                self.assertEqual(sum(rows[0]["tests"].count("assert ") == 64
                                     for rows, _ in graded if rows[0]["suite"] == "code"), 3)
                pin = json.loads(tasks.PIN.read_text())
                self.assertEqual(set(pin["runs"]), {*MODELS, "30", "31", "wording"})
                self.assertEqual(pin["identity"]["candidate"], KEY)
                self.assertEqual(report["style_slots"], dict(contract="specification", request="email"))
                self.assertEqual(report["score_key"], initial.KEY)
                self.assertEqual(report["candidate"], KEY)
                self.assertEqual((report["positive_controls"], report["retention_controls"]), (48, 168))
                self.assertEqual(len(report["retention"]), 13)
                rows = report["scores"]
                self.assertEqual([rows[k]["counts"][initial.KEY] for k in ("contract", "request", "both", "code")],
                                 [2, 1, 1, 3])
                sealed = json.loads(tasks.VERDICTS.read_text())["checks"]
                self.assertEqual(set(sealed), {*previous, "email", "specification"})
                self.assertEqual(set(sealed["email"]["decisions"]), set(MODELS))
                self.assertIn("scores specification of 24", log.getvalue())
                self.assertIn("scores email of 24", log.getvalue())
                self.assertIn(KEY, log.getvalue())
                self.assertNotIn(repr(initial.KEY), log.getvalue())
                tasks.VERDICTS.write_text("{}")
                with self.assertRaisesRegex(ValueError, "digest"):
                    tasks.assess()
                (root/(KEY+".json")).write_text("{}")
                with self.assertRaisesRegex(ValueError, "digest"):
                    tasks.read()


if __name__ == "__main__":
    unittest.main()
