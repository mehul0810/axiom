"""Exercise the new comparison with synthetic answers only."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from evals import nano22b_grades as grades
from evals.nano22b_grades import collect, controls


def sample(key, flags):
    cases = [dict(id=str(i), suite="instruction", passed=flag, answer=f"{key}-{i}",
                  finish_reason="stop", prompt_tokens=5 if key == controls.QWEN else 8,
                  route="phrases" if i == 0 else "fallback") for i, flag in enumerate(flags)]
    return dict(model=key, passed=sum(flags), scores={"instruction": sum(flags)}, cases=cases)


class Assessment(unittest.TestCase):
    def setUp(self):
        self.arms = [
            sample(collect.PARENT, [True, True, False, False]),
            sample(collect.BASE, [False, False, False, False]),
            sample(collect.REPEAT, [False, True, False, False]),
            sample(collect.RAW, [True, False, True, True]),
            sample(collect.KEY, [True, False, False, True]),
            sample(controls.QWEN, [True, True, True, True]),
        ]

    def compare(self):
        return grades.compare("blind", range(4), self.arms)

    def test_retention_and_pair_deltas(self):
        report = self.compare()
        self.assertEqual(report["versus_parent"][collect.KEY], dict(gains=1, losses=1))
        self.assertEqual(report["versus_parent"][collect.RAW], dict(gains=3, losses=0))
        self.assertEqual(report["versus_repeat"], dict(gains=3, losses=1))
        self.assertEqual(report["paired_vs_repeat"], dict(gains=1, losses=0))
        self.assertEqual(report["paired_vs_parent"][collect.KEY], dict(gains=0, losses=1))
        self.assertEqual(report["complete"][controls.QWEN], 2)
        self.assertEqual(report["routes"], dict(phrases=1, fallback=3))
        self.assertEqual(report["correct_by_route"], dict(phrases=1, fallback=1))

    def test_reject_changed_prompt_or_verdict(self):
        row = self.arms[0]["cases"][0]
        row["prompt_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "Nano prompts"):
            self.compare()
        row["prompt_tokens"] -= 1
        row["answer"] = self.arms[1]["cases"][0]["answer"]
        with self.assertRaisesRegex(ValueError, "Inconsistent verdict"):
            self.compare()
        self.arms.pop()
        with self.assertRaisesRegex(ValueError, "Incomplete model"):
            self.compare()

    def test_signature_guard_and_execution_differ(self):
        ref = "def scale(data):\n    return data + 1"
        cases = [dict(expected=ref)] * 5
        rows = [dict(answer=ref, passed=True),
                dict(answer="def scale(data):\n    return data", passed=False),
                dict(answer="def scale(data):\n    pass\n    return data + 1", passed=True),
                dict(answer="def scale(wrong):\n    return wrong", passed=False),
                dict(answer="def broken(", passed=False)]
        self.assertEqual(grades.code_metrics(cases, rows),
                         dict(function_names=4, signatures=3, guard=2, guarded_execution=1))

    def test_blind_and_pilot_isolation(self):
        # Distinct task ids separate two packets using the same original grader.
        groups = {name: [dict(id=name + "-1", suite="implementation", prompt="Example.")]
                  for name in ("blind", "pilot")}
        runs = {k: [dict(model=collect.RAW, cases=[
            dict(id=k+"-1", answer="placeholder", prompt_tokens=6, generation_tokens=1,
                 finish_reason="stop")])] for k in groups}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (patch.multiple(grades, COUNT=2, VERDICTS=root/"v", GRADES=root/"g", REPORT=root/"r"),
                  patch.object(grades, "check_frozen", return_value="sealed"),
                  patch.object(grades.PAIRED["blind"], "grade", return_value=True) as fresh,
                  patch.object(grades.PAIRED["pilot"], "grade", return_value=False) as old):
                grades.grade_once(groups, runs)
                decisions = json.loads(grades.VERDICTS.read_text())
                for k, cases in groups.items():
                    arm = runs[k][0]
                    grades.pilot.score("blind", cases, arm, decisions)
                    self.assertEqual(arm["passed"], int(k == "blind"))
                self.assertFalse(decisions)
                fresh.assert_called_once()
                old.assert_called_once()

    def test_saved_results_block_execution(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "grades.json"
            path.write_text("{}")
            with patch.object(grades, "VERDICTS", path):
                with self.assertRaises(FileExistsError):
                    grades.grade_once({}, {})

    def test_failed_freeze_rejects_grading(self):
        with self.assertRaisesRegex(ValueError, "assessment sizes"):
            grades.check_frozen({"blind": [0] * 40})


if __name__ == "__main__":
    unittest.main()
