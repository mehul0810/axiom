"""CPU-only recovery checks use synthetic model answers with no checkpoint access."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evals import nano34_recovery_replay as replay, nano34_recovery_tasks as tasks
from evals.nano34_recovery_tasks import BASE, KEY, MODELS, worker
from test_nano34_tasks import EXAMPLE, controls, grade


def paths(module, tmp):
    root = Path(tmp)
    return patch.multiple(module, RUN=root, PIN=root/"first.json", VERDICTS=root/"votes.json",
                          REPORT=root/"report.json")


class RecoveryTests(unittest.TestCase):
    def test_separate_storage_and_worker_inputs(self):
        for module in (tasks, replay):
            self.assertEqual((module.BASE, module.KEY), ("nano-3.3", "nano-3.4r"))
            for name in ("PIN", "REPORT", "RUN", "VERDICTS"):
                target = getattr(module, name)
                self.assertNotIn(target, (getattr(module.protocol, name), getattr(module.archive, name)))
        with self.assertRaises(ValueError):
            worker.generate(["q"] * 96)
        with self.assertRaises(ValueError):
            worker.generate([{"prompt": "q", "expected": "a"}] * 192)
        with self.assertRaises(ValueError):
            worker.run_prompts([""] * 96)
        with self.assertRaisesRegex(ValueError, "prompt-only"):
            worker.collect(None, [dict(id="one", prompt="q", expected="a")], KEY)
        controls = dict(models={k: {"weights": k} for k in tasks.archive.MODELS})
        with (patch.object(tasks.protocol, "previous", return_value=({}, controls, {})),
              patch.object(worker, "model", return_value=dict(parent="wrong", weights="new"))):
            with self.assertRaisesRegex(ValueError, "3.3"):
                tasks.identity()

    def test_collect_exercises_and_reuse_only_same_case_and_probe(self):
        groups, previous, peer = controls()
        info = dict(weights="recovery", parent="synthetic")
        stamp = dict(candidate=KEY, models={KEY: info})
        outputs = deepcopy([row for name in tasks.PACKETS for row in groups[name][1][BASE]])
        outputs[0]["answer"] = ""
        outputs[95]["answer"] = ""
        for i in (144, 168):
            outputs[i]["answer"] = EXAMPLE

        def process(args, **kwargs):
            self.assertEqual(args[-2:], ["--exercises", KEY])
            self.assertEqual(json.loads(kwargs["input"]),
                             [r["prompt"] for name in tasks.PACKETS for r in groups[name][0]])
            return SimpleNamespace(stdout=json.dumps(dict(key=KEY, info=info, rows=outputs)))

        with (TemporaryDirectory() as tmp, paths(tasks, tmp), redirect_stdout(StringIO()),
              patch.object(tasks, "identity", return_value=stamp),
              patch.object(tasks.protocol, "previous", return_value=previous),
              patch.object(tasks.archive, "previous", return_value=peer),
              patch.object(tasks.archive, "read", return_value=groups),
              patch.object(tasks.subprocess, "run", side_effect=process) as invoke,
              patch.object(tasks.old, "grade_code", side_effect=grade) as references,
              patch.object(tasks.old, "execute", return_value=True) as execute):
            tasks.read(True)
            self.assertRaises(FileExistsError, tasks.read, True)
            result = tasks.assess(True)
            self.assertEqual(result, tasks.assess())
            self.assertRaises(FileExistsError, tasks.assess, True)
            invoke.assert_called_once()
            self.assertEqual((references.call_count, execute.call_count), (3, 2))
            self.assertEqual((result["baseline"], result["candidate"]), (BASE, KEY))
            self.assertEqual((result["graded"], result["reused"]), (3, 213))
            self.assertEqual(set(result["code_status"]), set(MODELS))
            self.assertEqual(result["scores"]["both"]["counts"][KEY], 1)
            self.assertEqual(result["scores"]["code"]["counts"][MODELS[-1]], 1)
            self.assertEqual(result["retention"]["code30"]["raw"]["losses"], 1)
            self.assertEqual(result["retention"]["arithmetic31"]["raw"]["losses"], 1)
            for row in result["scores"].values():
                self.assertEqual(set(row["counts"]), set(MODELS))
            self.assertNotIn(f'"{tasks.protocol.KEY}"', json.dumps(result))
            tasks.VERDICTS.write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                tasks.assess()
            (tasks.RUN/"answers.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                tasks.read()

    def test_replay_collect_and_grade_use_only_frozen_parent_and_recovery(self):
        rows = [dict(id=f"prompt-{i}", prompt="Which one?") for i in range(743)]
        stamp = dict(model=dict(weights="recovery", parent="test"))
        arm = dict(model=KEY, identity=stamp["model"],
                   metrics=dict(tokens_including_stops=743, generation_seconds=1., peak_mlx_bytes=123),
                   cases=[dict(id=r["id"], route="language", prompt_tokens=6, answer="",
                               finish_reason="stop", generation_tokens=1) for r in rows])
        groups = dict(public=rows[:143], other=rows[143:663])
        prior = replay.prior
        raw = dict(after=dict(familiar=[], earlier=[]), lengths=[109]*330+[247], updated=[1.]*331)
        with (TemporaryDirectory() as tmp, paths(replay, tmp), redirect_stdout(StringIO()),
              patch.object(replay, "identity", return_value=stamp),
              patch.object(prior.repeat.original, "packets", return_value=(groups, rows[:663])),
              patch.object(prior.transfer, "cases", return_value=rows[663:]),
              patch.object(replay.refs.previous.runner, "invoke", return_value=arm) as invoke,
              patch.object(replay, "retention", return_value=raw) as retention):
            self.assertRaises(FileNotFoundError, replay.read)
            answers, controls, metrics = replay.read(True)
            self.assertEqual(controls, raw)
            self.assertEqual([len(v) for v in answers.values()], [143, 520, 80])
            self.assertRaises(FileExistsError, replay.read, True)
            invoke.assert_called_once_with(worker, rows, KEY)
            retention.assert_called_once_with()
            evidence = dict(verdicts="synthetic")
            result = dict(scores={}, checks={}, retention={})
            with (patch.object(replay.protocol, "previous", return_value={}),
                  patch.object(replay.protocol, "recovery", return_value={}),
                  patch.object(replay, "files", return_value={}),
                  patch.object(replay, "digest", return_value="synthetic"),
                  patch.object(prior.repeat.original, "read", return_value=(groups, {}, None)),
                  patch.object(replay.archive, "read", return_value=(answers, raw, metrics)),
                  patch.object(replay.shared, "public_controls", return_value=({}, {})) as public,
                  patch.object(replay.shared, "compare", return_value=(result, evidence)) as compare,
                  patch.object(replay.shared, "verify_prior") as verify):
                record = replay.assess(True)
                self.assertEqual(record, replay.assess())
                self.assertEqual((record["candidate"], record["baseline"]), (KEY, BASE))
                self.assertEqual(public.call_args.kwargs, dict(step=replay.archive, prior_step=replay.archive.archive))
                self.assertEqual(compare.call_args.kwargs, dict(left=BASE, right=KEY, verdicts=replay.VERDICTS))
                self.assertEqual(verify.call_args.kwargs, dict(earlier=replay.archive.BASE, candidate=KEY))
            (replay.RUN/"retention.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                replay.read()
