"""Synthetic scoring checks. No real samples, generation, training or submitted code."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import evals

missing = None
try:
    from evals import nano29 as trial
except ModuleNotFoundError as exc:
    if exc.name not in ("numpy", "tokenizers"):
        raise
    missing = exc.name


def literal_cases(name, tasks):
    return [dict(id=f"{name}-{i}", pair=f"{name}-{i//2}", task=t, suite="instruction",
                 expected=str(i), form="literal") for i,t in enumerate(tasks)]


def history():
    return dict(before={"test":[0, 2]}, after={"test":[0, 3]},
                lengths=[1, 3], original=[1., 9.], updated=[2., 3.])


def packet():
    tasks = {}
    for name, suites in (("holdout", trial.grades.holdout18.SUITES),
                         ("code", trial.grades.holdout18_code.SUITES),
                         ("expanded", tuple(trial.public.SUITES))):
        tasks[name] = [dict(id=f"{name}-{i}", prompt=f"item-{name}-{i}", suite=suites[i%len(suites)])
                       for i in range(trial.refs.OLD.public_set.SIZES[name])]
    for name in trial.NEW:
        tasks[name] = literal_cases(name, ["language"]*40 + list(trial.MIXED)*12 + ["code"]*16)
    for name, count in zip(trial.OLD, [160, 80, 120], strict=True):
        tasks[name] = literal_cases(name, list(trial.MIXED)*(count//2))
    arms = {}
    for model in trial.MODELS:
        arms[model] = {}
        for name, cases in tasks.items():
            if name in trial.OLD and model not in (trial.BASE, trial.KEY):
                continue
            arms[model][name] = [
                dict(id=c["id"], answer="x", prompt_tokens=3, generation_tokens=1,
                     route="language", finish_reason="stop") for c in cases]
    return tasks, arms


@unittest.skipIf(missing, f"Nano scoring requires {missing}")
class Scores(unittest.TestCase):
    def test_exact_literal_only(self):
        answers = ["  Word\n", "word", "Word.", "Word extra", "01", "  1\t"]
        cases = [dict(id=i, suite="instruction", expected="Word" if i < 4 else "1")
                 for i in range(len(answers))]
        rows = trial.literal(cases, [dict(answer=a) for a in answers])
        self.assertEqual([r["passed"] for r in rows], [True, False, False, False, False, True])

    def test_partial_answers_do_not_make_complete_pairs(self):
        cases = literal_cases("test", ["language"]*4)
        rows = {k:[dict(id=c["id"], suite=c["suite"], passed=i in hits)
                   for i,c in enumerate(cases)]
                for k,hits in [(trial.BASE, {0, 2}), (trial.KEY, {0, 1})]}
        score = trial.compare(cases, rows, paired=True)
        self.assertEqual(score["complete"], {trial.BASE:0, trial.KEY:1})
        self.assertEqual(score["raw"]["gains"], score["raw"]["losses"])
        self.assertEqual(score["raw"]["paired"]["gains"], 1)
        self.assertEqual(score["raw"]["lost_ids"], ["test-2"])
        cases[0]["pair"], cases[-1]["pair"] = cases[-1]["pair"], cases[0]["pair"]
        with self.assertRaisesRegex(ValueError, "pair"):
            trial.compare(cases, rows, paired=True)

    def test_retention_checks_indices_and_uses_total_likelihood(self):
        sizes = {"test":2176}
        result = trial.retention_summary(history(), sizes)
        self.assertEqual((result["gains"], result["losses"]), (1, 1))
        self.assertEqual(result["groups"]["test"]["lost_ids"], [2])
        self.assertEqual(result["prose"], dict(rows=2, targets=4, before=2.5, after=1.25))
        for bad in (dict(before={"test":[1,1]}), dict(after={"test":[2176]}),
                    dict(lengths=[1,0]), dict(updated=[3.]), dict(original=[1.,float("nan")])):
            with self.assertRaises(ValueError):
                trial.retention_summary(dict(history(), **bad), sizes)

    def test_preflight_rejects_missing_controls_reordered_responses_and_mixed_roles(self):
        tasks, arms = packet()
        rows = arms[trial.KEY]["fresh"]
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaises(ValueError):
            trial.submissions(tasks, arms)
        rows[0], rows[1] = rows[1], rows[0]
        rows[0]["route"] = "specialist"
        with self.assertRaises(ValueError):
            trial.submissions(tasks, arms)
        rows[0]["route"] = "language"
        del arms[trial.refs.QWEN]["confirm"]
        with self.assertRaises(ValueError):
            trial.submissions(tasks, arms)

    def synthetic_grade(self, stack):
        tasks, arms = packet()
        arms[trial.KEY]["code"][0]["answer"] = "other"
        for name in trial.NEW:
            for i in [40, 41, 64, 65]:
                arms[trial.KEY][name][i]["answer"] = f" {i}\n"
        items = trial.submissions(tasks, arms)
        self.assertEqual(len(items), 230)
        with patch.object(trial.grades, "grade", return_value=True) as isolated:
            cache = trial.execution.verdicts(items)
            self.assertEqual(isolated.call_count, 47)
            self.assertEqual(cache["distinct"], 47)
        stack.enter_context(patch.object(trial.refs.OLD, "raw_rows", return_value={"test":range(2176)}))
        stack.enter_context(patch.object(trial.grades, "grade", side_effect=AssertionError))
        for mod in {trial.grades.holdout18, *trial.public.SUITES.values()}:
            is_code = mod is trial.public.SUITES["humanevalplus"]
            stack.enter_context(patch.object(mod, "grade", return_value=False,
                                             side_effect=AssertionError if is_code else None))
        return tasks, arms, cache

    def test_five_arms_grade_distinct_programs_once_and_require_consistent_verdicts(self):
        with ExitStack() as stack:
            tasks, arms, cache = self.synthetic_grade(stack)
            votes = cache["answers"]
            report = trial.score(tasks, arms, history(), votes)
            scores = report["scores"]
            self.assertEqual(scores["public"]["counts"][trial.KEY], 46)
            self.assertEqual(scores["fresh"]["counts"][trial.KEY], 4)
            self.assertEqual(scores["confirm"]["complete"][trial.KEY], 2)
            self.assertEqual(scores["fresh"]["mixed"]["complete"][trial.KEY], 1)
            self.assertNotIn("pairs", scores["confirm"]["tasks"]["extraction"])
            self.assertEqual(scores["fresh"]["tasks"]["code"]["pairs"], 8)
            self.assertEqual(set(scores["old_transfer"]["counts"]), {trial.BASE, trial.KEY})
            self.assertEqual(set(scores["public"]["vs"]), {*trial.refs.PEERS, trial.refs.QWEN})
            self.assertFalse(report["checks"]["retention"])
            self.assertEqual(report, json.loads(json.dumps(report)))
            bad = votes.copy()
            bad.pop(next(iter(bad)))
            with self.assertRaisesRegex(ValueError, "verdict"):
                trial.score(tasks, arms, history(), bad)
            conflicting = dict(votes)
            conflicting[next(iter(votes))] = False
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                trial.score(tasks, arms, history(), conflicting)

    def test_write_once_and_recount_with_no_execution(self):
        with ExitStack() as stack:
            tasks, arms, cache = self.synthetic_grade(stack)
            scores = trial.score(tasks, arms, history(), cache["answers"])["scores"]
            stack.enter_context(patch.object(trial, "print", create=True))
            folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            fake = SimpleNamespace(__file__=__file__, MODELS=trial.MODELS, PINS=folder/"inputs.json",
                                   read=lambda: (tasks, arms, history()))
            fake.PINS.write_text("{}")
            stack.enter_context(patch.object(evals, "nano29_collect", fake, create=True))
            stack.enter_context(patch.object(trial.prior, "REPORT", folder/"previous.json"))
            stack.enter_context(patch.object(trial.prior, "VERDICTS", folder/"old.json"))
            stack.enter_context(patch.object(trial, "REPORT", folder/"report.json"))
            stack.enter_context(patch.object(trial, "VERDICTS", folder/"verdicts.json"))
            previous = dict(scores, fresh=scores["old_fresh"], confirm=scores["old_confirm"])
            trial.prior.VERDICTS.write_text(json.dumps(cache))
            trial.prior.REPORT.write_text(json.dumps(dict(scores=previous,verdicts=trial.digest(trial.prior.VERDICTS))))
            with patch.object(trial.execution, "verdicts", return_value=cache) as run:
                sealed = trial.assess(grade=True)
                self.assertEqual(sealed, trial.assess())
                with self.assertRaises(FileExistsError):
                    trial.assess(grade=True)
                run.assert_called_once()
            original = trial.prior.VERDICTS.read_bytes()
            trial.prior.VERDICTS.write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                trial.assess()
            trial.prior.VERDICTS.write_bytes(original)
            trial.VERDICTS.write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                trial.assess()


if __name__ == "__main__":
    unittest.main()
