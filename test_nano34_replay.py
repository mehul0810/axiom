"""Verify the Nano 3.3 public and historical seals without any private weights or responses."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evals import nano34_replay as replay
from evals.nano34_replay import BASE, KEY, SETS, archive, shared


def paths(root):
    return patch.multiple(replay, RUN=root, PIN=root / "first.json", REPORT=root / "report.json",
                          VERDICTS=root / "verdicts.json")


def historical():
    return dict(after=dict(familiar=[10], earlier=[]), lengths=[109] * 330 + [247], updated=[1.] * 331)


class HistoricalTests(unittest.TestCase):
    def test_verified_controls_and_loss_recovery(self):
        published = replay.previous()
        self.assertEqual(published["candidate"], "nano-3.3")
        self.assertEqual(sum(published["scores"][k]["total"] for k in SETS), 743)
        self.assertEqual(sum(published["scores"][k]["counts"][BASE] for k in SETS), 98)
        self.assertEqual(published["scores"]["public"]["counts"], {
            archive.BASE: 1, BASE: 1, "pythia-70m": 0, "smollm2-135m": 4, "qwen35-4b": 91})
        self.assertEqual(published["retention"]["after"], 1017)
        raw = historical()
        raw["after"]["familiar"].extend([1415, 1505])
        tasks = {k: [] for k in SETS}
        legacy = replay.recovery(published, tasks, tasks, raw)
        self.assertEqual(legacy["logic"]["recovered_ids"], [1505])
        self.assertEqual(legacy["sequences"], dict(previous_losses=8, recovered=1, missing=7))
        self.assertEqual(legacy["generated"]["previous_losses"], 3)
        with patch.object(replay, "ARCHIVE_SHA", "0" * 64), self.assertRaises(ValueError):
            replay.previous()

    def test_collect_once_and_verify_prose_and_response_seals(self):
        rows = [dict(id=str(i), prompt="Item " + str(i)) for i in range(743)]
        with self.assertRaisesRegex(ValueError, "prompt-only"):
            replay.worker.collect(None, [dict(rows[0], expected="answer")], KEY)
        stamp = dict(candidate=KEY, baseline=BASE, model=dict(weights="new", parent="frozen"))
        cases = [dict(id=row["id"], answer="", route="language", prompt_tokens=7,
                      finish_reason="stop", generation_tokens=1) for row in rows]
        arm = dict(model=KEY, identity=stamp["model"], cases=cases,
                   metrics=dict(tokens_including_stops=743, generation_seconds=1., peak_mlx_bytes=1000))
        groups = dict(public=rows[:143], other=rows[143:663])
        raw = historical()
        with (TemporaryDirectory() as tmp, paths(Path(tmp)), redirect_stdout(StringIO()),
              patch.object(replay, "identity", return_value=stamp),
              patch.object(replay.prior.repeat.original, "packets", return_value=(groups, rows[:663])),
              patch.object(replay.prior.transfer, "cases", return_value=rows[663:]),
              patch.object(replay.refs.previous.runner, "invoke", return_value=arm) as invoke,
              patch.object(replay, "retention", return_value=raw) as retention):
            self.assertRaises(FileNotFoundError, replay.read)
            answers, controls, _ = replay.read(True)
            self.assertEqual([len(v) for v in answers.values()], [143, 520, 80])
            self.assertEqual(controls, raw)
            self.assertEqual(answers, replay.read()[0])
            self.assertRaises(FileExistsError, replay.read, True)
            invoke.assert_called_once_with(replay.worker, rows, KEY)
            retention.assert_called_once_with()
            (replay.RUN / "retention.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                replay.read()

    def test_sealed_recount_uses_33_and_protects_verdict_hash(self):
        published = replay.previous()
        answers = {name: [] for name in SETS}
        raw = historical()
        rows = {name: dict(total=0, counts={BASE: 0, KEY: 0}, raw=dict(gains=0, losses=0)) for name in SETS}
        result = dict(scores=rows, retention=dict(total=2176, before=1, after=1, gains=0, losses=0, prose={}))
        items = {"unchanged": {"source": "code"}}
        with (TemporaryDirectory() as tmp, paths(Path(tmp)), redirect_stdout(StringIO()),
              patch.object(replay, "files", return_value={}),
              patch.object(replay, "read", return_value=(answers, raw, {})),
              patch.object(archive, "read", return_value=(answers, raw, {})),
              patch.object(replay, "previous", return_value=published),
              patch.object(replay.prior.repeat.original, "read", return_value=(answers, {}, None)),
              patch.object(replay.prior.transfer, "cases", return_value=[]),
              patch.object(shared, "public_controls", return_value=(items, {"unchanged": True})) as controls,
              patch.object(shared, "verify_prior") as verify, patch.object(shared.trial, "submissions", return_value=items),
              patch.object(shared.trial, "score", return_value=dict(result, checks=dict(no_lost_successes=True))),
              patch.object(shared, "transfer", return_value=rows["transfer"]),
              patch.object(shared.trial.execution, "verdicts", return_value=dict(answers={}, distinct=0)) as executor):
            record = replay.assess(True)
            self.assertEqual((record["candidate"], record["baseline"]), (KEY, BASE))
            self.assertEqual((record["reused"], record["graded"]), (1, 0))
            self.assertEqual(controls.call_args.kwargs, dict(step=archive, prior_step=archive.archive))
            self.assertEqual(verify.call_args.kwargs, dict(earlier=archive.BASE, candidate=KEY))
            self.assertEqual(record, replay.assess())
            self.assertEqual(record, json.loads(replay.REPORT.read_text()))
            self.assertRaises(FileExistsError, replay.assess, True)
            replay.VERDICTS.write_text("{}")
            self.assertRaises(ValueError, replay.assess)
            executor.assert_called_once_with({})


if __name__ == "__main__":
    unittest.main()
