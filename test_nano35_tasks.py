"""Exercise the frozen 3.4/3.5 score boundary using synthetic submissions only."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evals import nano35_tasks as tasks
from evals.nano35_tasks import BASE, KEY, MODELS, archive, old, worker
from test_nano34_tasks import EXAMPLE, controls, grade


def fixture():
    groups, prior, peers = controls()
    for _, arms in groups.values():
        del arms[archive.archive.BASE]
        arms[BASE] = deepcopy(arms[archive.BASE])
    # Make the paired controls distinguishable from 3.3.
    groups["fresh"][1][BASE][3]["answer"] = EXAMPLE
    suites = tasks.controls.suites(groups)
    history = {k: grade(cases, {BASE: arms[BASE]}) for k, (cases, arms) in suites.items()}
    scores, retention, status = archive.scores(suites, history, prior[2], peers[2])
    return groups, (dict(scores=scores, retention=retention, code_status=status), {}, history), peers


class FixedExerciseTests(unittest.TestCase):
    def test_invalid_inputs_and_wrong_parent(self):
        self.assertRaisesRegex(ValueError, "unlabeled", worker.run_prompts, ["q"]*192, BASE)
        self.assertRaisesRegex(ValueError, "Unknown exercise model", worker.run_prompts, ["q"]*48, "nano-3.4r")
        for prompts in (["q"]*191, ["q"]*48, [""]*192, [{"prompt": "q"}]*192):
            with self.assertRaisesRegex(ValueError, "unlabeled"):
                worker.exercises(prompts)
        with patch.object(tasks, "ARCHIVE_SHA", "0"*64), self.assertRaisesRegex(ValueError, "digest"):
            tasks.previous()
        models = {k: {"weights": k} for k in MODELS if k != KEY}
        with (patch.object(tasks, "previous", return_value=({}, {"models": models}, {})),
              patch.object(worker, "model", return_value=dict(weights="new", parent="nano-3.4r")),
              self.assertRaisesRegex(ValueError, "3.4 parent")):
            tasks.identity()

    def test_only_changed_answers_graded_and_reports_bound_to_first_responses(self):
        groups, prior, peers = fixture()
        model = dict(weights="new", parent="frozen", format="roles")
        responses = deepcopy([r for name in tasks.PACKETS for r in groups[name][1][BASE]])
        responses[95]["answer"] = ""  # arithmetic regression
        responses[144+3]["answer"] = ""  # previously correct specification
        for i in (144, 168):
            responses[i]["answer"] = EXAMPLE

        def invoke(args, **kwargs):
            self.assertEqual(args[-2:], ["--exercises", KEY])
            self.assertEqual(json.loads(kwargs["input"]),
                             [r["prompt"] for name in tasks.PACKETS for r in groups[name][0]])
            return SimpleNamespace(stdout=json.dumps(dict(key=KEY, info=model, rows=responses)))

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            with (patch.multiple(tasks, RUN=root, PIN=root/"first", REPORT=root/"report", VERDICTS=root/"votes"),
                  patch.object(tasks, "identity", return_value=dict(candidate=KEY, models={KEY: model})),
                  patch.object(tasks, "previous", return_value=prior),
                  patch.object(archive, "read", return_value=groups),
                  patch.object(archive.archive, "previous", return_value=peers),
                  patch.object(tasks.subprocess, "run", side_effect=invoke) as generate,
                  patch.object(old, "execute", return_value=True) as execute,
                  patch.object(old, "grade_code", side_effect=grade) as reference):
                responses[0]["prompt_tokens"] += 1
                with self.assertRaisesRegex(ValueError, "tokenization"):
                    tasks.read(True)
                self.assertFalse((root/"answers.json").exists())
                responses[0]["prompt_tokens"] -= 1
                generate.reset_mock()
                tasks.read(True)
                self.assertRaises(FileExistsError, tasks.read, True)
                record = tasks.assess(True)
                self.assertEqual(record, tasks.assess())
                self.assertRaises(FileExistsError, tasks.assess, True)
                generate.assert_called_once()
                self.assertEqual((reference.call_count, execute.call_count), (2, 2))
                self.assertEqual((record["reused"], record["graded"]), (213, 3))
                self.assertEqual((record["baseline"], record["candidate"]), (BASE, KEY))
                self.assertEqual(len(record["retention"]), 13)
                self.assertEqual(record["retention"]["arithmetic31"]["raw"]["losses"], 1)
                scores = record["scores"]
                self.assertEqual(scores["both"]["counts"][KEY], 1)
                self.assertEqual(scores["specification"]["raw"]["losses"], 1)
                self.assertEqual(scores["specification"]["raw"]["gains"], 1)
                self.assertTrue(all(set(v["counts"]) == set(MODELS) for v in scores.values()))
                self.assertEqual(scores["code"]["counts"][MODELS[-1]], 1)
                scores["code"]["counts"][BASE] += 1
                self.assertRaises(ValueError, tasks.verify_prior, record, prior[0])
                tasks.VERDICTS.write_text("{}")
                self.assertRaisesRegex(ValueError, "digest", tasks.assess)
                (root/"answers.json").write_text("{}")
                self.assertRaisesRegex(ValueError, "digest", tasks.read)
