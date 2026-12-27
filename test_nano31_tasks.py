"""Exercise score and first-response integrity tests. No private weights or responses."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evals import nano31_tasks as tasks


def blank(cases, models):
    arms = {k: [dict(answer="", stopped=True) for _ in cases] for k in models}
    votes = {k: {r["id"]: "rejected" for r in cases if r["suite"] == "code"} for k in models}
    return arms, votes


class Exercises(unittest.TestCase):
    def test_reject_labels_before_inference_and_delegate_baselines(self):
        for bad in ([dict(prompt="q", expected="a")] * 48, ["a"] * 47, [""] * 48):
            with self.assertRaises(ValueError):
                tasks.generate(tasks.KEY, bad)
        prompts = ["one question"] * 48
        with self.assertRaises(ValueError):
            tasks.generate("unknown", prompts)
        with patch.object(tasks.prior, "generate", return_value="generated") as old:
            for name in tasks.MODELS:
                if name != tasks.KEY:
                    self.assertEqual(tasks.generate(name, prompts), "generated")
                    old.assert_called_with(name, prompts)

    def test_counts_strict_integer_and_each_lost_answer(self):
        cases = tasks.packet()
        arms, votes = blank(cases, tasks.MODELS)
        one = [i for i, r in enumerate(cases) if r["suite"] == "one"]
        two = [i for i, r in enumerate(cases) if r["suite"] == "two"]
        i, j = one[0], two[0]
        arms[tasks.BASE][i]["answer"] = cases[i]["expected"]
        arms[tasks.KEY][i]["answer"] = "Answer " + cases[i]["expected"]
        arms[tasks.KEY][j]["answer"] = " " + cases[j]["expected"] + "\n"
        k = next(i for i, r in enumerate(cases) if r["suite"] == "code")
        arms[tasks.KEY][k]["answer"] = "def process(v): return v"
        votes[tasks.KEY][cases[k]["id"]] = "passed"
        score = tasks.scores(cases, arms, votes)
        self.assertEqual(score["code"]["raw"]["gains"], 1)
        self.assertEqual(score["one"]["counts"][tasks.KEY], 0)
        self.assertEqual(score["two"]["counts"][tasks.KEY], 1)
        self.assertEqual(score["arithmetic"]["total"], 24)
        self.assertEqual(score["arithmetic"]["raw"]["lost_ids"], [cases[i]["id"]])
        self.assertEqual(score["arithmetic"]["raw"]["delta_pp"], 0)
        votes[tasks.KEY][cases[k]["id"]] = "rejected"
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            tasks.scores(cases, arms, votes)
        del votes[tasks.KEY][cases[k]["id"]]
        with self.assertRaisesRegex(ValueError, "Missing"):
            tasks.scores(cases, arms, votes)

    def test_collection_uses_only_strings_and_cannot_relabel_old_responses(self):
        info = dict(weights="fixture")
        rows = [dict(index=i, answer="", stopped=True, generation_tokens=1, prompt_tokens=2)
                for i in range(48)]
        result = SimpleNamespace(stdout=json.dumps(dict(key=tasks.KEY, info=info, rows=rows)))
        pin = dict(identity=dict(models={tasks.KEY: info}), runs={})
        cases = tasks.packet()
        with TemporaryDirectory() as tmp, patch.object(tasks, "RUN", Path(tmp)), \
                patch.object(tasks.subprocess, "run", return_value=result) as invoke, redirect_stdout(StringIO()):
            self.assertEqual(tasks.once(tasks.KEY, "fresh", cases, pin, True), rows)
            self.assertEqual(json.loads(invoke.call_args.kwargs["input"]), [r["prompt"] for r in cases])
            self.assertEqual(tasks.once(tasks.KEY, "fresh", cases, pin, False), rows)
            invoke.assert_called_once()
            with self.assertRaisesRegex(ValueError, "Different collection packet"):
                tasks.once(tasks.KEY, "fresh", cases[::-1], pin, False)
            (Path(tmp) / (tasks.KEY + ".json")).write_text("{}")
            with self.assertRaisesRegex(ValueError, "Unexpected file digest"):
                tasks.once(tasks.KEY, "fresh", cases, pin, False)
            with self.assertRaisesRegex(ValueError, "Different collection packet"):
                tasks.once(tasks.KEY, "fresh", cases, pin, True)

    def test_separate_controls_and_read_only_recount(self):
        cases, past = tasks.packet(), tasks.prior.packet()
        fresh, new_votes = blank(cases, tasks.MODELS)
        old, old_votes = blank(past, [tasks.BASE, tasks.KEY])
        prior_scores = tasks.scores(past, old, old_votes, historical=True)
        votes = [dict(positive_controls=24, decisions=new_votes),
                 dict(positive_controls=24, decisions={tasks.KEY: old_votes[tasks.KEY]})]
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            with patch.multiple(tasks, PIN=root/"pin", REPORT=root/"report", VERDICTS=root/"votes"), \
                    patch.object(tasks.prior, "REPORT", root/"old"), \
                    patch.object(tasks, "identity", return_value={}), \
                    patch.object(tasks, "historical_votes", return_value=old_votes[tasks.BASE]), \
                    patch.object(tasks, "read", return_value=((cases, fresh), (past, old))), \
                    patch.object(tasks.prior, "grade_code", side_effect=votes) as grader:
                tasks.save(tasks.PIN, dict(identity={}))
                tasks.save(tasks.prior.REPORT, dict(scores=prior_scores))
                report = tasks.assess(True)
                self.assertEqual(grader.call_count, 2)
                self.assertEqual(set(grader.call_args.args[1]), {tasks.KEY})
                self.assertEqual(report["retention"], prior_scores)
                self.assertEqual(report, tasks.assess())
                self.assertEqual(grader.call_count, 2)
                with self.assertRaises(FileExistsError):
                    tasks.assess(True)
                tasks.VERDICTS.write_text("{}")
                with self.assertRaises(ValueError):
                    tasks.assess()


if __name__ == "__main__":
    unittest.main()
