"""Exercise sealed Nano 3.3 comparisons using synthetic strings and CPU-only graders."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evals import nano34_tasks as tasks
from evals.nano34_tasks import BASE, KEY, MODELS, archive, old
from test_nano33_tasks import EXAMPLE, fixtures, grade


def controls():
    earlier, peer = fixtures()
    groups = {}
    for name, (rows, arms) in earlier.items():
        before = {k: v for k, v in arms.items() if k != archive.archive.BASE}
        before[BASE] = deepcopy(arms[archive.BASE])
        groups[name] = rows, before
    suites = archive.archive.suites(groups)
    checks = {name: grade(rows, {BASE: arms[BASE]}) for name, (rows, arms) in suites.items()}
    scores, retained, status = archive.scores(suites, checks, peer[2])
    return groups, (dict(scores=scores, retention=retained, code_status=status), {}, checks), peer


class ExerciseTests(unittest.TestCase):
    def test_worker_input_and_prior_identity(self):
        for key, rows in ((BASE, ["q"]*192), (KEY, ["q"]*191), (KEY, [{"prompt": "q"}]*192)):
            with self.assertRaisesRegex(ValueError, "unlabeled"):
                tasks.worker.generate(key, rows)
        with patch.object(tasks, "ARCHIVE_SHA", "0"*64), self.assertRaisesRegex(ValueError, "digest"):
            tasks.previous()

    def test_preserve_all_verdicts_without_execution(self):
        groups, previous, peer = controls()
        for _, arms in groups.values():
            del arms[archive.BASE]
            arms[KEY] = deepcopy(arms[BASE])
        suites = archive.archive.suites(groups)
        with (TemporaryDirectory() as tmp, patch.object(tasks, "VERDICTS", Path(tmp)/"votes"),
              patch.object(old, "execute") as execute, patch.object(old, "grade_code") as grade_code):
            checks, info = tasks.decisions(suites, previous[2], "sealed", True, None)
            self.assertEqual(info["reused"], 216)
            self.assertEqual(info["graded"], 0)
            self.assertEqual((checks, info), tasks.decisions(suites, previous[2], "sealed", False, info))
            scores, retained, status = tasks.scores(suites, checks, previous[2], peer[2])
            tasks.verify_prior(dict(scores=scores, retention=retained, code_status=status), previous[0])
            self.assertTrue(all(r["raw"]["losses"] == r["raw"]["gains"] == 0 for r in retained.values()))
            item = next(iter(checks["30"]["decisions"][KEY]))
            checks["30"]["decisions"][KEY][item] = "failed"
            tasks.VERDICTS.write_text(json.dumps(dict(first="sealed", checks=checks)))
            with self.assertRaisesRegex(ValueError, "unchanged"):
                tasks.decisions(suites, previous[2], "sealed", True, None)
            execute.assert_not_called()
            grade_code.assert_not_called()

    def test_collect_then_grade_changes_and_recount(self):
        groups, previous, peer = controls()
        model = dict(weights="new")
        stamp = dict(candidate=KEY, models={KEY: model})
        responses = deepcopy([r for name in tasks.PACKETS for r in groups[name][1][BASE]])
        responses[0]["answer"] = ""  # lose the previous 3.0 solution
        responses[95]["answer"] = ""  # lose the previous arithmetic success
        for i in (144, 145, 168):
            responses[i]["answer"] = EXAMPLE

        def process(args, **kwargs):
            self.assertEqual(args[-2:], ["--exercises", KEY])
            self.assertEqual(json.loads(kwargs["input"]),
                             [r["prompt"] for name in tasks.PACKETS for r in groups[name][0]])
            return SimpleNamespace(stdout=json.dumps(dict(key=KEY, info=model, rows=responses)))

        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            root = Path(folder)
            with (patch.multiple(tasks, RUN=root, PIN=root/"first", REPORT=root/"report", VERDICTS=root/"votes"),
                  patch.object(tasks, "identity", return_value=stamp),
                  patch.object(tasks, "previous", return_value=previous),
                  patch.object(archive, "read", return_value=groups),
                  patch.object(archive, "previous", return_value=peer),
                  patch.object(tasks.subprocess, "run", side_effect=process) as worker,
                  patch.object(old, "execute", return_value=True) as execute,
                  patch.object(old, "grade_code", side_effect=grade) as references):
                responses[0]["prompt_tokens"] += 1
                with self.assertRaisesRegex(ValueError, "tokenization"):
                    tasks.read(True)
                self.assertFalse((root/"answers.json").exists())
                responses[0]["prompt_tokens"] -= 1
                worker.reset_mock()
                tasks.read(True)
                self.assertRaises(FileExistsError, tasks.read, True)
                report = tasks.assess(True)
                self.assertEqual(report, tasks.assess())
                self.assertRaises(FileExistsError, tasks.assess, True)
                worker.assert_called_once()
                self.assertEqual((references.call_count, execute.call_count), (3, 3))
                self.assertEqual((report["reused"], report["graded"]), (212, 4))
                self.assertEqual((report["baseline"], report["candidate"]), (BASE, KEY))
                scores, retained = report["scores"], report["retention"]
                self.assertEqual([scores[k]["counts"][KEY] for k in (*tasks.STYLES, "both", "code")],
                                 [2, 1, 1, 3])
                self.assertTrue(all(set(r["counts"]) == set(MODELS) for r in scores.values()))
                self.assertEqual(scores["code"]["counts"][MODELS[-1]], 1)
                self.assertEqual(len(retained), 13)
                self.assertEqual(retained["code30"]["raw"]["lost_ids"], [groups["30"][0][0]["id"]])
                self.assertEqual(retained["arithmetic31"]["raw"]["lost_ids"], [groups["31"][0][-1]["id"]])
                scores["code"]["counts"][BASE] += 1
                with self.assertRaisesRegex(ValueError, "baseline"):
                    tasks.verify_prior(report, previous[0])
                tasks.VERDICTS.write_text("{}")
                with self.assertRaisesRegex(ValueError, "digest"):
                    tasks.assess()
                (root/"answers.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "digest"):
                    tasks.read()


if __name__ == "__main__":
    unittest.main()
