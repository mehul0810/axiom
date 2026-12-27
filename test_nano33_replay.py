"""The historical replay keeps the confirmed control separate from the first 3.2 trial."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evals import nano33_replay as replay
from evals.nano33_replay import BASE, KEY, SETS, archive, shared


def paths(root):
    return patch.multiple(replay, RUN=root, PIN=root / "first.json", REPORT=root / "report.json",
                          VERDICTS=root / "verdicts.json")


def historical():
    return dict(after=dict(familiar=[10], earlier=[]), lengths=[109] * 330 + [247], updated=[1.] * 331)


class Replay33(unittest.TestCase):
    def test_verified_archive_and_every_model_slot(self):
        previous = replay.previous()
        self.assertEqual(previous["candidate"], "nano-3.2r")
        self.assertEqual(previous["score_key"], "nano-3.2")
        self.assertEqual(sum(previous["scores"][k]["total"] for k in SETS), 743)
        self.assertEqual(sum(previous["scores"][k]["counts"][shared.KEY] for k in SETS), 94)
        self.assertEqual(previous["scores"]["public"]["counts"], {
            archive.BASE: 1, shared.KEY: 1, "pythia-70m": 0, "smollm2-135m": 4, "qwen35-4b": 91})
        self.assertEqual(previous["retention"]["after"], 1025)

        # Synthetic unchanged scores retain the 3.2r arm in place of the legacy name.
        def repeat(item):
            if not isinstance(item, dict):
                return item
            result = {k: repeat(v) for k, v in item.items() if k != archive.BASE}
            if shared.KEY in result:
                result[BASE] = result[KEY] = result.pop(shared.KEY)
            if "before" in result:
                result["before"] = result["after"]
            return result

        result = repeat(previous)
        replay.verify_prior(result, previous)
        scores = result["scores"]
        for row, key in ((scores["public"]["counts"], BASE), (scores["fresh"]["complete"], "qwen35-4b"),
                         (scores["categories"]["ifeval"]["counts"], "smollm2-135m"),
                         (scores["confirm"]["tasks"]["language"]["counts"], "pythia-70m"),
                         (result["retention"]["prose"], "before")):
            saved = row[key]
            row[key] += 1
            with self.subTest(field=key), self.assertRaises(ValueError):
                replay.verify_prior(result, previous)
            row[key] = saved
        with patch.object(replay, "ARCHIVE_SHA", "0" * 64), self.assertRaises(ValueError):
            replay.previous()

    def test_previous_logic_misses_are_not_new_losses(self):
        previous = replay.previous()
        cases = {name: [] for name in SETS}
        raw = historical()
        raw["after"]["familiar"].append(1505)
        record = replay.recovery(previous, cases, cases, raw)
        self.assertEqual(record["logic"], dict(lost_ids=[1453, 1505], recovered_ids=[1505], missing_ids=[1453]))
        self.assertEqual(record["sequences"], dict(previous_losses=2, recovered=1, missing=1))
        previous["retention"]["groups"]["familiar"]["lost_ids"] = [1453]
        with self.assertRaises(ValueError):
            replay.recovery(previous, cases, cases, raw)

    def test_replay_collects_once_without_hidden_labels(self):
        rows = [dict(id=str(i), prompt="Item " + str(i)) for i in range(743)]
        with self.assertRaisesRegex(ValueError, "prompt-only"):
            replay.worker.collect(None, [dict(rows[0], expected="no")], KEY)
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

    def test_reuse_reconstructs_confirmed_verdicts_and_rejects_drift(self):
        self.assertNotEqual(archive.VERDICTS, shared.VERDICTS)
        historical_items, historical_votes = {"item": "old"}, {"item": True}
        evidence = dict(reused=1, graded=0, distinct=0, verdicts="hash")
        published = dict(files={"file": "hash"}, **evidence)
        controls = ({}, {})
        with (patch.object(replay.baseline, "read", return_value=({}, {}, {})),
              patch.object(shared, "previous", return_value={}),
              patch.object(shared, "public_controls", return_value=controls),
              patch.object(shared.trial, "submissions", return_value=historical_items),
              patch.object(shared, "decisions", return_value=(historical_votes, evidence)) as decisions):
            self.assertEqual(replay.public_controls({}, {}, {}, published), (historical_items, historical_votes))
            decisions.assert_called_once_with(archive.VERDICTS, historical_items, controls,
                                              published["files"], False, published)
            published["reused"] = 0
            self.assertRaises(ValueError, replay.public_controls, {}, {}, {}, published)

    def test_sealed_verdict_recount_never_executes_again(self):
        published = replay.previous()
        answers = {name: [] for name in SETS}
        raw = historical()
        rows = {name: dict(total=0, counts={BASE: 0, KEY: 0}, raw=dict(gains=0, losses=0)) for name in SETS}
        result = dict(scores=rows, retention=dict(total=2176, before=1, after=1, gains=0, losses=0, prose={}))
        votes = dict(answers={}, distinct=0)
        with (TemporaryDirectory() as tmp, paths(Path(tmp)), redirect_stdout(StringIO()),
              patch.object(replay, "files", return_value={}),
              patch.object(replay, "read", return_value=(answers, raw, {})),
              patch.object(archive, "read", return_value=(answers, raw, {})),
              patch.object(replay, "previous", return_value=published),
              patch.object(replay.prior.repeat.original, "read", return_value=(answers, {}, None)),
              patch.object(replay.prior.transfer, "cases", return_value=[]),
              patch.object(replay, "public_controls", return_value=({}, {})),
              patch.object(replay, "verify_prior"), patch.object(shared.trial, "submissions", return_value={}),
              patch.object(shared.trial, "score", return_value=dict(result, checks=dict(no_lost_successes=True))),
              patch.object(shared, "transfer", return_value=rows["transfer"]),
              patch.object(shared.trial.execution, "verdicts", return_value=votes) as executor):
            record = replay.assess(True)
            self.assertEqual((record["candidate"], record["baseline"]), (KEY, BASE))
            self.assertEqual(record, replay.assess())
            self.assertEqual(record, json.loads(replay.REPORT.read_text()))
            self.assertRaises(FileExistsError, replay.assess, True)
            replay.VERDICTS.write_text("{}")
            self.assertRaises(ValueError, replay.assess)
            executor.assert_called_once_with({})


if __name__ == "__main__":
    unittest.main()
