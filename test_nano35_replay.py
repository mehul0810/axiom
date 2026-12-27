"""Check the original 3.4 comparison and CPU-only replay lifecycle."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evals import nano35_replay as replay
from evals.nano35_replay import BASE, KEY, SETS, archive, shared
from test_nano34_replay import historical


def paths(root):
    return patch.multiple(replay, RUN=root, PIN=root/"first", REPORT=root/"report", VERDICTS=root/"votes")


class HistoricalTests(unittest.TestCase):
    def test_original_controls_are_not_recovery_controls(self):
        published = replay.previous()
        self.assertEqual((BASE, KEY), ("nano-3.4", "nano-3.5"))
        self.assertEqual(sum(published["scores"][k]["total"] for k in SETS), 743)
        self.assertEqual(sum(published["scores"][k]["counts"][BASE] for k in SETS), 98)
        self.assertEqual(published["retention"]["after"], 1016)
        self.assertEqual(published["scores"]["public"]["counts"], {
            archive.BASE: 1, BASE: 1, "pythia-70m": 0, "smollm2-135m": 4, "qwen35-4b": 91})
        old = json.loads(archive.PIN.read_text())["identity"]
        with (patch.object(archive, "identity", return_value=old),
              patch.object(replay.worker, "model", return_value=dict(parent=old["model"]["parent"])),
              self.assertRaisesRegex(ValueError, "parent")):
            replay.identity([])
        with patch.object(replay, "ARCHIVE_SHA", "0"*64), self.assertRaisesRegex(ValueError, "digest"):
            replay.previous()

    def test_bind_prompts_runs_and_retention(self):
        rows = [dict(id=str(i), prompt=f"Item {i}") for i in range(743)]
        with self.assertRaisesRegex(ValueError, "prompt-only"):
            replay.worker.collect(None, [dict(rows[0], expected="target")], KEY)
        stamp = dict(candidate=KEY, baseline=BASE, model=dict(weights="new", parent="base"))
        cases = [dict(id=row["id"], answer="", route="language", prompt_tokens=7,
                      finish_reason="stop", generation_tokens=1) for row in rows]
        arm = dict(model=KEY, identity=stamp["model"], cases=cases,
                   metrics=dict(tokens_including_stops=743, generation_seconds=1., peak_mlx_bytes=1))
        groups = dict(public=rows[:143], other=rows[143:663])
        with (TemporaryDirectory() as tmp, paths(Path(tmp)), redirect_stdout(StringIO()),
              patch.object(replay, "identity", return_value=stamp),
              patch.object(replay.prior.repeat.original, "packets", return_value=(groups, rows[:663])),
              patch.object(replay.prior.transfer, "cases", return_value=rows[663:]),
              patch.object(replay.refs.previous.runner, "invoke", return_value=arm) as invoke,
              patch.object(replay, "retention", return_value=historical()) as retention):
            self.assertRaises(FileNotFoundError, replay.read)
            answers, _, _ = replay.read(True)
            self.assertEqual([len(v) for v in answers.values()], [143, 520, 80])
            self.assertEqual(answers, replay.read()[0])
            self.assertRaises(FileExistsError, replay.read, True)
            invoke.assert_called_once_with(replay.worker, rows, KEY)
            retention.assert_called_once_with()
            (replay.RUN/"retention.json").write_text("{}")
            self.assertRaisesRegex(ValueError, "digest", replay.read)

    def test_reuse_reconstructs_the_34_verdict_chain(self):
        step = archive.archive
        previous = {"files": {}, "reused": 1, "graded": 0}
        earlier, control = {"public": ["old"]}, {"public": ["baseline"]}
        with (patch.object(step, "read", return_value=(earlier, {}, {})),
              patch.object(archive, "previous", return_value={"candidate": step.KEY}),
              patch.object(shared, "public_controls", return_value=("items", "votes")) as history,
              patch.object(shared.trial, "submissions", return_value="new_items") as submissions,
              patch.object(shared, "decisions", return_value=("new_votes", {"reused": 1, "graded": 0})) as count):
            self.assertEqual(replay.public_controls({"public": []}, {}, control, previous), ("new_items", "new_votes"))
            self.assertEqual(history.call_args.kwargs, dict(step=step, prior_step=step.archive))
            self.assertEqual(submissions.call_args.args[1],
                             {shared.trial.BASE: earlier, shared.trial.KEY: control})
            count.assert_called_once_with(archive.VERDICTS, "new_items", ("items", "votes"), {}, False, previous)
            with self.assertRaisesRegex(ValueError, "3.4 public"):
                replay.public_controls({"public": []}, {}, control, dict(previous, graded=1))

    def test_aggregate_recount_rejects_changed_verdicts(self):
        published = replay.previous()
        answers = {k: [] for k in SETS}
        raw = historical()
        items = {"unchanged": {"source": "code"}}
        rows = {k: dict(total=0, counts={BASE: 0, KEY: 0}, raw=dict(gains=0, losses=0)) for k in SETS}
        with (TemporaryDirectory() as tmp, paths(Path(tmp)), redirect_stdout(StringIO()),
              patch.object(replay, "files", return_value={}),
              patch.object(replay, "read", return_value=(answers, raw, {})),
              patch.object(archive, "read", return_value=(answers, raw, {})),
              patch.object(replay, "previous", return_value=published),
              patch.object(replay.prior.repeat.original, "read", return_value=(answers, {}, None)),
              patch.object(replay.prior.transfer, "cases", return_value=[]),
              patch.object(replay, "public_controls", return_value=(items, {"unchanged": True})),
              patch.object(shared, "verify_prior") as verify,
              patch.object(shared.trial, "submissions", return_value=items),
              patch.object(shared.trial, "score", return_value=dict(scores=rows, checks=dict(no_lost_successes=True))),
              patch.object(shared, "transfer", return_value=rows["transfer"]),
              patch.object(shared.trial.execution, "verdicts", return_value=dict(answers={}, distinct=0)) as executor):
            report = replay.assess(True)
            self.assertEqual((report["reused"], report["graded"]), (1, 0))
            self.assertEqual(verify.call_args.kwargs, dict(earlier=archive.BASE, candidate=KEY))
            self.assertEqual(report, replay.assess())
            self.assertRaises(FileExistsError, replay.assess, True)
            replay.VERDICTS.write_text("{}")
            self.assertRaisesRegex(ValueError, "digest", replay.assess)
            executor.assert_called_once_with({})
