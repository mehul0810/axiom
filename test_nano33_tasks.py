"""CPU checks with synthetic answers and votes. Do not load decoders or execute code."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evals import nano33_tasks as tasks
from evals.nano33_tasks import BASE, KEY, MODELS, archive, old


def responses():
    return [dict(index=i, prompt_tokens=2, answer="", generation_tokens=1, stopped=True)
            for i in range(48)]


def grade(cases, arms):
    decisions = {k: {r["id"]: "passed" if a["answer"] else "rejected"
                     for r, a in zip(cases, rows, strict=True) if r["suite"] == "code"}
                 for k, rows in arms.items()}
    return dict(positive_controls=24, decisions=decisions)


EXAMPLE = "def process(values): return values"


def fixtures():
    variants = archive.wording.variants()
    rows = (old.packet(), archive.prior.packet(), [r for mode in archive.wording.MODES
                                                  for r in variants[mode]], archive.packet())
    control = {k: (cases, {m: responses() for m in archive.MODELS if k == "fresh" or m in (BASE, archive.BASE)})
               for k, cases in zip(tasks.PACKETS, rows, strict=True)}
    control["30"][1][BASE][0]["answer"] = EXAMPLE
    control["31"][1][BASE][-1]["answer"] = rows[1][-1]["expected"]
    control["fresh"][1][MODELS[-1]][2]["answer"] = EXAMPLE
    packets = archive.suites(control)
    past = {k: grade(cases, arms if k in tasks.STYLES else {BASE: arms[BASE]})
            for k, (cases, arms) in packets.items()}
    previous = {k: {r["id"]: "rejected" for r in cases if r["suite"] == "code"}
                for k, (cases, _) in packets.items() if k not in tasks.STYLES}
    scores, retention, status = archive.scores(packets, past, previous)
    report = dict(**archive.LABELS, scores=scores, retention=retention, code_status=status)
    return control, (report, {}, past)


class ExerciseReplay(unittest.TestCase):
    def test_reject_prior_decoder_labeled_inputs_and_changed_archive(self):
        prompts = ["question"] * 192
        for key, rows in ((BASE, prompts), (KEY, prompts[:-1]), (KEY, [dict(prompt="x")]*192)):
            with self.assertRaisesRegex(ValueError, "unlabeled"):
                tasks.generate(key, rows)
        with patch.object(tasks, "ARCHIVE_SHA", "0"*64):
            with self.assertRaisesRegex(ValueError, "digest"):
                tasks.previous()

    def test_candidate_only_grading_retains_real_names_and_individual_losses(self):
        control, previous = fixtures()
        stamp = dict(candidate=KEY, models={KEY: dict(weights="synthetic")})
        rows = [row for _ in tasks.PACKETS for row in responses()]
        for i in (144, 145, 168):
            rows[i]["answer"] = EXAMPLE

        def worker(args, **kwargs):
            self.assertEqual(args[-1], KEY)
            self.assertEqual(json.loads(kwargs["input"]),
                             [r["prompt"] for k in tasks.PACKETS for r in control[k][0]])
            arm = dict(key=KEY, info=stamp["models"][KEY], rows=rows)
            return SimpleNamespace(stdout=json.dumps(arm))

        with TemporaryDirectory() as folder, redirect_stdout(StringIO()) as log:
            root = Path(folder)
            with (patch.multiple(tasks, RUN=root, REPORT=root/"report", PIN=root/"pin", VERDICTS=root/"votes"),
                  patch.object(tasks, "identity", return_value=stamp),
                  patch.object(tasks, "previous", return_value=previous),
                  patch.object(archive, "read", return_value=control),
                  patch.object(tasks.subprocess, "run", side_effect=worker) as run,
                  patch.object(old, "grade_code", side_effect=grade) as check):
                rows[-1]["prompt_tokens"] = 1
                with self.assertRaisesRegex(ValueError, "tokenization"):
                    tasks.read(collect=True)
                self.assertFalse((root/"answers.json").exists())
                rows[-1]["prompt_tokens"] = 2
                run.reset_mock()
                tasks.read(collect=True)
                with self.assertRaises(FileExistsError):
                    tasks.read(collect=True)
                report = tasks.assess(grade=True)
                self.assertEqual(report, tasks.assess())
                with self.assertRaises(FileExistsError):
                    tasks.assess(grade=True)
                run.assert_called_once()
                self.assertEqual(check.call_count, 9)
                self.assertTrue(all(set(call.args[1]) == {KEY} for call in check.call_args_list))
                self.assertEqual(sum(call.args[0][0]["tests"].count("assert ") == 64
                                     for call in check.call_args_list), 3)
                self.assertEqual((report["baseline"], report["candidate"]), (BASE, KEY))
                scores, retained = report["scores"], report["retention"]
                self.assertEqual([scores[k]["counts"][KEY] for k in ("specification", "email", "both", "code")],
                                 [2, 1, 1, 3])
                self.assertTrue(all(set(v["counts"]) == set(MODELS) for v in scores.values()))
                self.assertEqual(scores["code"]["counts"][MODELS[-1]], 1)
                self.assertEqual(len(retained), 13)
                self.assertEqual(retained["code30"]["raw"]["lost_ids"], [control["30"][0][0]["id"]])
                self.assertEqual(retained["arithmetic31"]["raw"]["lost_ids"], [control["31"][0][-1]["id"]])
                self.assertNotIn(repr(tasks.initial.KEY), log.getvalue())
                scores["code"]["counts"][BASE] += 1
                with self.assertRaisesRegex(ValueError, "baseline exercise"):
                    tasks.verify_prior(report, previous[0])
                tasks.VERDICTS.write_text("{}")
                with self.assertRaisesRegex(ValueError, "digest"):
                    tasks.assess()
                (root/"answers.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "digest"):
                    tasks.read()


if __name__ == "__main__":
    unittest.main()
