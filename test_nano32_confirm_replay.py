"""Synthetic 3.2r replay checks. No private responses, GPU or submitted code."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evals import nano32_confirm_replay as replay
from evals.nano32_confirm_replay import BASE, KEY, SETS, baseline, shared


def controls(root):
    return patch.multiple(replay, RUN=root, PIN=root / "pin.json", REPORT=root / "report.json",
                          VERDICTS=root / "verdicts.json")


def sample(n, start=0):
    return [dict(id=str(i), prompt=f"item {i}") for i in range(start, start + n)]


def response(rows, stamp):
    cases = [dict(id=row["id"], answer="example", finish_reason="stop", route="language",
                  generation_tokens=1, prompt_tokens=10) for row in rows]
    return dict(model=KEY, cases=cases, identity=stamp["model"],
                metrics=dict(tokens_including_stops=len(rows), generation_seconds=1., peak_mlx_bytes=1000))


class ConfirmReplay(unittest.TestCase):
    def test_identity_and_unlabeled_worker(self):
        with self.assertRaisesRegex(ValueError, "prompt-only"):
            replay.worker.collect(None, [dict(id="a", prompt="a", expected="b")], KEY)
        rows = sample(2)
        stamp = dict(model=dict(weights="checked", parent="base"))
        arm = response(rows, stamp)
        shared.validate(rows, arm, stamp, key=KEY)
        for invalid in (dict(arm, model=shared.KEY), dict(arm, identity={}),
                        dict(arm, cases=arm["cases"][::-1])):
            with self.assertRaises(ValueError):
                shared.validate(rows, invalid, stamp, key=KEY)

    def test_collect_full_replay_once_and_refuse_tampered_files(self):
        rows = sample(743)
        tasks = dict(public=rows[:143], other=rows[143:663])
        stamp = dict(candidate=KEY, score_key=shared.KEY, model=dict(weights="new", parent="base"))
        raw = dict(after={}, lengths=[109] * 330 + [247], updated=[1.] * 331)
        with (TemporaryDirectory() as tmp, controls(Path(tmp)), redirect_stdout(io.StringIO()),
              patch.object(replay, "identity", return_value=stamp),
              patch.object(replay.prior.repeat.original, "packets", return_value=(tasks, rows[:663])),
              patch.object(replay.prior.transfer, "cases", return_value=rows[663:]),
              patch.object(replay.refs.previous.runner, "invoke", return_value=response(rows, stamp)) as worker,
              patch.object(replay, "retention", return_value=raw) as retention):
            with self.assertRaises(FileNotFoundError):
                replay.read()
            result = replay.read(collect=True)
            self.assertEqual([len(v) for v in result[0].values()], [143, 520, 80])
            self.assertEqual(json.loads(replay.PIN.read_text())["identity"]["candidate"], KEY)
            self.assertEqual(replay.read(), result)
            with self.assertRaises(FileExistsError):
                replay.read(collect=True)
            (replay.RUN / "retention.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                replay.read()
            worker.assert_called_once_with(replay.worker, rows, KEY)
            retention.assert_called_once_with()

    def test_scorer_preserves_names_and_gates_without_regrading(self):
        trial = shared.trial
        sizes = dict(zip(SETS, (143, 80, 80, 160, 80, 120, 80), strict=True))
        raw = dict(after={"test": []}, lengths=[109] * 330 + [247], updated=[1.] * 331)
        tasks = {name: [] for name in SETS[:-1]}
        answers = dict(tasks, transfer=[])

        def row(n, left, right):
            return dict(total=n, counts={left: 0, right: 0}, raw=dict(gains=0, losses=0, lost_ids=[]))

        def table(left, right):
            return dict(categories={k: row(1, left, right) for k in shared.public.SUITES},
                        **{k: row(n, left, right) for k, n in sizes.items()})

        history = dict(total=2176, before=0, after=0, gains=0, losses=0,
                       prose=dict(before=1., after=1.), groups=dict(test=dict(before=0, after=0, lost_ids=[])))
        archived = dict(scores=table(baseline.BASE, BASE), retention=history)
        archived["scores"]["transfer"]["counts"][BASE] = 1
        original = dict(scores=table(trial.BASE, trial.KEY), retention=history,
                        checks=dict(no_lost_successes=True, retention=True, prose_preserved=True))
        transfer = row(80, trial.BASE, trial.KEY)
        transfer["counts"][trial.BASE] = 1
        transfer["raw"].update(losses=1, lost_ids=["synthetic"])

        with (TemporaryDirectory() as tmp, controls(Path(tmp)), redirect_stdout(io.StringIO()),
              patch.object(replay, "files", return_value={"fixture": "hash"}),
              patch.object(replay, "read", return_value=(answers, raw, {})),
              patch.object(baseline, "read", return_value=(answers, raw, {})),
              patch.object(replay.prior.repeat.original, "read", return_value=(tasks, {}, None)),
              patch.object(replay.prior.transfer, "cases", return_value=[]),
              patch.object(shared, "previous", return_value=archived),
              patch.object(shared, "public_controls", return_value=({}, {})),
              patch.object(shared, "transfer", return_value=transfer),
              patch.object(trial, "submissions", return_value={}),
              patch.object(trial, "score", side_effect=lambda *_: deepcopy(original)),
              patch.object(trial.execution, "verdicts", return_value=dict(answers={}, distinct=0)) as grade):
            record = replay.assess(grade=True)
            self.assertEqual(record["candidate"], KEY)
            self.assertEqual(record["score_key"], shared.KEY)
            self.assertEqual(set(record["scores"]["public"]["counts"]), {BASE, shared.KEY})
            self.assertFalse(record["checks"]["no_lost_successes"])
            self.assertEqual(record, replay.assess())
            self.assertRaises(FileExistsError, replay.assess, True)
            replay.VERDICTS.write_text("{}")
            self.assertRaisesRegex(ValueError, "digest", replay.assess)
            grade.assert_called_once_with({})


if __name__ == "__main__":
    unittest.main()
