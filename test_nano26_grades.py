"""Synthetic first answers only. No prompts from the evaluation or code execution."""
from itertools import product
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from evals import nano26_grades as scoring
from evals.nano26_grades import BASE, KEY, OLD, PARENT, QWEN, RAW


def fixture():
    suites = dict(holdout=["repoqa"]*15 + ["ifeval"]*16 + ["bfcl"]*10 + ["gsm8k"]*16,
                  code=["mbppplus", "humanevalplus"]*8, expanded=list(scoring.public.SUITES)*10,
                  instruction=["instruction"]*100, implementation=["implementation"]*100,
                  reading=["instruction"]*200)
    groups = {}
    for name, categories in suites.items():
        groups[name] = []
        for i, suite in enumerate(categories):
            identifier = f"{name}-{i}"
            case = dict(id=identifier, suite=suite, prompt=f"synthetic task {identifier}",
                        expected="42", form="literal", pair=f"{name}/pair-{i//2}", cell=f"cell-{i//50}")
            if suite == "ifeval":
                case.update(params={}, rule="startend:quotation")
            elif suite == "bfcl":
                case.update(function="example", params={"a": [1]})
            groups[name].append(case)
    def response(model, case):
        return dict(id=case["id"], answer="wrong", finish_reason="stop", generation_tokens=3,
                    prompt_tokens=9 if model == QWEN else 10,
                    route="language" if model in (OLD, RAW, PARENT) else "fallback")
    arms = {m: {k: [response(m, c) for c in cases] for k, cases in groups.items()}
            for m in scoring.MODELS}
    return groups, arms


class PairedStatistics(unittest.TestCase):
    def test_bootstrap_percentiles_match_enumeration(self):
        differences = [-2, -1, 0, 0, 1, 2]
        draws = sorted(sum(draw) for draw in product(differences, repeat=len(differences)))
        expected = [round(100 * draws[(i * len(draws) - 1)//40] / 12, 4) for i in (1, 39)]
        self.assertEqual(scoring._interval(differences, 12), expected)
        self.assertEqual(scoring._interval([0]*25, 50), [0, 0])

    def test_individual_loss_remains_visible_within_tied_pair(self):
        def rows(values):
            return [dict(id=str(i), suite="instruction", passed=bool(v)) for i, v in enumerate(values)]
        before = rows([1, 0] + [0]*8)
        after = rows([0, 1] + [1]*8)
        d = scoring._change(before, after, cluster=True, track=True)
        self.assertEqual((d["gains"], d["losses"], d["lost_ids"]), (9, 1, ["0"]))
        self.assertEqual((d["unit_gains"], d["unit_losses"], d["p"]), (4, 0, .125))
        self.assertEqual((d["delta_pp"], d["ci95_pp"]), (80, [40, 100]))
        self.assertEqual(scoring._change(before, before, cluster=True)["p"], 1)


class FirstAnswers(unittest.TestCase):
    def setUp(self):
        self.groups, self.arms = fixture()

    def test_matched_reports_and_grade_only_recount(self):
        for row in self.arms[KEY]["instruction"][:8]:
            row["answer"] = "42"
        for model, indices in ((BASE, (0, 1)), (KEY, (0, 2))):
            for index in indices:
                self.arms[model]["reading"][index]["answer"] = "42"
        for model, index in ((OLD, 0), (PARENT, 1), (RAW, 2)):
            self.arms[model]["reading"][index]["answer"] = "42"
        self.arms[KEY]["code"][0]["answer"] = "42"
        self.arms[BASE]["holdout"][0]["answer"] = "42"
        self.arms[QWEN]["implementation"][0]["answer"] = "42"
        entries = scoring.submissions(self.groups, self.arms)
        self.assertEqual(len(entries), 6 * (16 + 30 + 100))
        grades = {k: answer == "42" for k, (_, _, answer) in entries.items()}
        forbidden = AssertionError("Code grading in recount")
        with (patch.object(scoring.holdout18_code, "grade", side_effect=forbidden),
              patch.object(scoring.public.public_code, "grade", side_effect=forbidden),
              patch.object(scoring.unseen22.unseen19, "grade", side_effect=forbidden)):
            report = scoring.score(self.groups, self.arms, grades)
            self.assertEqual(report, scoring.score(self.groups, self.arms, grades))
        self.assertEqual(len(grades), len(entries))
        self.assertEqual(report, json.loads(json.dumps(report)))
        for token in ("synthetic task", "wrong", "prompt_tokens"):
            self.assertNotIn(token, json.dumps(report))
        self.assertEqual(report["public"]["total"], 143)
        self.assertEqual(report["public"]["counts"][KEY], 1)
        self.assertEqual(report["public"]["counts"][BASE], 1)
        self.assertEqual(report["public"]["integrated"]["lost_ids"], ["holdout-0"])
        self.assertEqual(report["categories"]["repoqa"]["integrated"]["losses"], 1)
        self.assertEqual(report["categories"]["mbppplus"]["integrated"]["gains"], 1)
        self.assertEqual(report["public"]["suites"][KEY]["mbppplus"], 1)
        self.assertEqual((report["fresh"]["total"], report["fresh"]["pairs"]), (400, 200))
        self.assertEqual(report["broad"]["counts"][KEY], 8)
        self.assertEqual(report["broad"]["complete"][KEY], 4)
        self.assertEqual(report["broad"]["integrated"]["paired"]["p"], .125)
        self.assertEqual(report["implementation"]["integrated_vs_qwen"]["losses"], 1)
        self.assertNotIn("lost_ids", report["implementation"]["raw_vs_qwen"])
        cell = report["cells"]["cell-0"]
        self.assertEqual((cell["total"], cell["pairs"]), (50, 25))
        self.assertEqual(cell["integrated"]["delta_pp"], 0)
        self.assertEqual(cell["integrated"]["paired"]["lost_ids"], ["reading/pair-0"])
        self.assertEqual(cell["integrated"]["paired"]["delta_pp"], -4)
        self.assertEqual(cell["raw"]["lost_ids"], ["reading-0"])
        self.assertEqual(cell["raw_vs_retained"]["lost_ids"], ["reading-1"])
        self.assertEqual(cell["complete"][RAW], 0)

    def test_reject_unpaired_missing_or_unmatched_inputs(self):
        for row, field, value in ((self.arms[KEY]["instruction"][0], "prompt_tokens", 2),
                                  (self.arms[RAW]["implementation"][0], "route", "fallback"),
                                  (self.arms[OLD]["expanded"][0], "id", "different"),
                                  (self.arms[BASE]["reading"][0], "generation_tokens", True),
                                  (self.groups["instruction"][2], "pair", "instruction/pair-0")):
            with self.subTest(field=field), patch.dict(row, {field: value}), self.assertRaises(ValueError):
                scoring.submissions(self.groups, self.arms)
        with self.assertRaises(ValueError):
            scoring.submissions(self.groups, {k: v for k, v in self.arms.items() if k != QWEN})
        with patch.dict(self.groups, code=[]), self.assertRaises(ValueError):
            scoring.submissions(self.groups, self.arms)
        a, b = self.groups["reading"][0], self.groups["reading"][50]
        a["cell"], b["cell"] = b["cell"], a["cell"]
        with self.assertRaisesRegex(ValueError, "cross-cell"):
            scoring.submissions(self.groups, self.arms)

    def test_cached_verdicts_are_total_strict_and_bound_to_the_answers(self):
        grades = dict.fromkeys(scoring.submissions(self.groups, self.arms), False)
        first = next(iter(grades))
        for bad in ({}, dict(grades, extra=True), {**grades, first: 0}, {**grades, first: True}):
            with self.assertRaises(ValueError):
                scoring.score(self.groups, self.arms, bad)
        self.arms[KEY]["implementation"][0]["answer"] = "edited"
        with self.assertRaisesRegex(ValueError, "verdicts"):
            scoring.score(self.groups, self.arms, grades)

    def test_code_routes_are_isolated_and_errors_propagate(self):
        for name, module in (("code", scoring.holdout18_code), ("expanded", scoring.public.public_code),
                             ("implementation", scoring.unseen22)):
            case = self.groups[name][0]
            with self.subTest(name=name), patch.object(module, "grade", return_value=False) as grader:
                self.assertIs(scoring.grade(name, case, "submission"), False)
                grader.assert_called_once_with(case, "submission")
                grader.return_value = 1
                with self.assertRaises(ValueError):
                    scoring.grade(name, case, "submission")
                grader.side_effect = RuntimeError("sandbox failed")
                with self.assertRaises(RuntimeError):
                    scoring.grade(name, case, "submission")
        with self.assertRaises(ValueError):
            scoring.grade("reading", self.groups["reading"][0], "text")
