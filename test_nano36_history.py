"""Synthetic 3.6 replay lifecycle. Never load a checkpoint, private answer or code runner."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from evals import nano36_history as history
from evals.nano36_history import BASE, KEY, MODELS, SETS, old, replay, shared, tasks
from test_nano34_replay import historical
from test_nano35_tasks import EXAMPLE, fixture, grade


def exercises(tmp):
    groups, earlier, peers = fixture()
    for _, arms in groups.values():
        del arms[tasks.archive.BASE]
        arms[BASE] = deepcopy(arms[tasks.BASE])
    suites = tasks.controls.suites(groups)
    checks = {k: grade(cases, {BASE: arms[BASE]}) for k, (cases, arms) in suites.items()}
    scores, retained, status = tasks.scores(suites, checks, earlier[2], peers[2])
    with patch.object(tasks, "VERDICTS", tmp/"archived"):
        _, info = tasks.decisions(suites, earlier[2], "old", True, None)
    report = dict(scores=scores, retention=retained, code_status=status, first="old", **info)
    rows = deepcopy([r for name in history.PACKETS for r in groups[name][1][BASE]])
    return groups, earlier, peers, report, rows


def paths(root):
    return patch.multiple(history, RUN=root, PIN=root/"pin", REPORT=root/"report")


class TestHistory(TestCase):
    def test_hash_bound_aggregate_and_reject_other_parents(self):
        past, other, packet, controls = history.previous()
        self.assertEqual(MODELS, ("nano-3.5", "nano-3.6", "pythia-70m", "smollm2-135m", "qwen35-4b"))
        self.assertEqual(sum(past["scores"][k]["total"] for k in SETS), 743)
        self.assertEqual(sum(past["scores"][k]["counts"][BASE] for k in SETS), 97)
        self.assertEqual(past["scores"]["public"]["counts"],
                         dict(zip(tasks.MODELS, (1, 1, 0, 4, 91), strict=True)))
        self.assertEqual((past["retention"]["after"], other["scores"]["both"]["counts"][BASE]), (1008, 0))
        for field in ("REPLAY_SHA", "TASKS_SHA"):
            with patch.object(history, field, "0"*64), self.assertRaisesRegex(ValueError, "digest"):
                history.previous()
        import model.nano36 as package
        with (patch.multiple(package, runtime=object(), prepare=object(), create=True),
              patch.object(history.worker, "identity", return_value={"parent": "different"}),
              patch.object(replay, "identity", return_value=packet),
              patch.object(tasks, "identity", return_value=controls["identity"]),
              patch.object(history.public, "digest", return_value=controls["prompts"]),
              self.assertRaisesRegex(ValueError, "parent")):
            history.identity([], [])

    def test_worker_inputs(self):
        for prompts in (["q"]*191, [" "]*192, [{"prompt": "x", "expected": "y"}]*192, ["q"*4097]*192):
            with self.assertRaisesRegex(ValueError, "unlabeled"):
                history.invoke(prompts)
        with self.assertRaisesRegex(ValueError, "prompt-only"):
            history.worker.collect(None, [dict(prompt="x", expected="answer")], KEY)
        data = dict(model=KEY, identity={}, rows=[dict(index=i) for i in range(1, 193)])
        with patch.object(history.subprocess, "run", return_value=SimpleNamespace(stdout=json.dumps(data))) as run:
            converted = history.invoke(["one"]*192)
            self.assertEqual([row["index"] for row in converted["rows"]], list(range(48))*4)
            self.assertEqual(run.call_args.args[0][-2:], [KEY, "96"])
            self.assertEqual(json.loads(run.call_args.kwargs["input"]), [dict(prompt="one")]*192)
            data["rows"][0]["index"] = 2
            run.return_value.stdout = json.dumps(data)
            with self.assertRaisesRegex(ValueError, "Unmatched exercise"):
                history.invoke(["one"]*192)

    def test_resume_after_interruption_and_preserve_first_answers(self):
        rows = [dict(id=str(i), prompt=f"Item {i}") for i in range(743)]
        groups = dict(public=rows[:143], other=rows[143:663])
        model = dict(weights="new", parent="base")
        stamp = dict(candidate=KEY, baseline=BASE, model=model, models={KEY: dict(model, format="roles")})
        cases = [dict(id=row["id"], answer="", route="language", prompt_tokens=7,
                      finish_reason="stop", generation_tokens=1) for row in rows]
        arm = dict(model=KEY, identity=model, cases=cases,
                   metrics=dict(tokens_including_stops=743, generation_seconds=1., peak_mlx_bytes=1))
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            root = Path(folder)
            control, _, _, _, outputs = exercises(root)
            response = dict(key=KEY, info=stamp["models"][KEY], rows=outputs)
            with paths(root), ExitStack() as stack:
                bind = stack.enter_context
                bind(patch.object(history, "previous"))
                bind(patch.object(tasks, "read", return_value=control))
                bind(patch.object(history, "identity", return_value=stamp))
                bind(patch.object(history.prior.repeat.original, "packets", return_value=(groups, rows[:663])))
                bind(patch.object(history.prior.transfer, "cases", return_value=rows[663:]))
                public = bind(patch.object(history.refs.previous.runner, "invoke", return_value=arm))
                seq = bind(patch.object(history, "retention", return_value=historical()))
                exercise = bind(patch.object(history, "invoke", side_effect=[TimeoutError, response]))
                with self.assertRaises(TimeoutError):
                    history.read(True)
                self.assertFalse(history.PIN.exists())
                result = history.read(True)
                self.assertEqual(result, history.read())
                self.assertEqual([len(v) for v in result[0].values()], [143, 520, 80])
                self.assertEqual(len(result[3]), 9)
                self.assertRaises(FileExistsError, history.read, True)
                public.assert_called_once_with(history, rows, KEY)
                seq.assert_called_once()
                self.assertEqual(exercise.call_count, 2)
                self.assertEqual(exercise.call_args.args[0],
                                 [r["prompt"] for name in history.PACKETS for r in control[name][0]])
                (root/"retention.json").write_text("{}")
                self.assertRaisesRegex(ValueError, "digest", history.read)

    def test_changed_submissions_and_complete_cpu_recount(self):
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()) as log:
            root = Path(folder)
            groups, prior, peers, reference, outputs = exercises(root)
            model = dict(weights="new", parent="old", format="roles")
            current = dict(key=KEY, info=model, rows=outputs)
            outputs[0]["prompt_tokens"] += 1
            with self.assertRaisesRegex(ValueError, "tokenization"):
                history.split(groups, current, model)
            outputs[0]["prompt_tokens"] -= 1
            outputs[95]["answer"] = ""
            outputs[147]["answer"] = ""
            for i in (144, 168):
                outputs[i]["answer"] = EXAMPLE
            packets = history.split(groups, current, model)
            archived = tasks.controls.suites(groups)
            answers = {k: [] for k in SETS}
            items = {"unchanged": {"source": "code"}}
            raw = historical()
            rows = {k: dict(total=0, counts={BASE: 0, KEY: 0}, raw=dict(gains=0, losses=0)) for k in SETS}
            result = dict(scores=rows, checks=dict(no_lost_successes=True),
                          retention=dict(total=2176, before=1, after=1, gains=0, losses=0, prose={}))
            with paths(root), ExitStack() as stack:
                bind = stack.enter_context
                bind(patch.object(history, "files", return_value={}))
                bind(patch.object(history, "previous", return_value=({}, reference, None, None)))
                bind(patch.object(history, "read", return_value=(answers, raw, {}, packets, archived)))
                bind(patch.object(tasks, "VERDICTS", root/"archived"))
                bind(patch.object(tasks, "previous", return_value=prior))
                bind(patch.object(tasks.peers, "previous", return_value=peers))
                execute = bind(patch.object(old, "execute", return_value=True))
                check = bind(patch.object(old, "grade_code", side_effect=grade))
                bind(patch.object(replay, "read", return_value=(answers, raw, {})))
                bind(patch.object(history.prior.repeat.original, "read", return_value=(answers, {}, None)))
                bind(patch.object(history.prior.transfer, "cases", return_value=[]))
                controls = bind(patch.object(shared, "public_controls", return_value=(items, {"unchanged": True})))
                verify = bind(patch.object(shared, "verify_prior"))
                bind(patch.object(replay.archive, "recovery", return_value={}))
                bind(patch.object(shared.trial, "submissions", return_value=items))
                bind(patch.object(shared.trial, "score", return_value=result))
                bind(patch.object(shared, "transfer", return_value=rows["transfer"]))
                runner = bind(patch.object(shared.trial.execution, "verdicts", return_value=dict(answers={}, distinct=0)))
                history.PIN.write_text("{}")
                first = history.assess(True)
                self.assertEqual((first["candidate"], first["baseline"]), (KEY, BASE))
                self.assertEqual(first["replay"]["reused"], 1)
                scored = first["exercises"]
                self.assertEqual((scored["reused"], scored["graded"]), (213, 3))
                self.assertEqual(scored["scores"]["both"]["counts"][KEY], 1)
                self.assertEqual(scored["scores"]["code"]["counts"][MODELS[-1]], 1)
                self.assertEqual(scored["scores"]["specification"]["raw"]["losses"], 1)
                self.assertEqual(scored["retention"]["arithmetic31"]["raw"]["losses"], 1)
                self.assertEqual(controls.call_args.kwargs, dict(step=replay, prior_step=replay.archive))
                self.assertEqual(verify.call_args.kwargs, dict(earlier=replay.BASE, candidate=KEY))
                self.assertEqual(first, history.assess())
                with patch("sys.argv", ["history"]):
                    history.main()
                self.assertIn("Set total nano-3.5 nano-3.6 gains losses", log.getvalue())
                self.assertIn("both 24 0 1 1 0", log.getvalue())
                self.assertRaises(FileExistsError, history.assess, True)
                self.assertEqual((execute.call_count, check.call_count), (2, 2))
                runner.assert_called_once_with({})
                for name in ("public_verdicts.json", "exercise_verdicts.json"):
                    path = root/name
                    data = path.read_bytes()
                    path.write_text("{}")
                    self.assertRaisesRegex(ValueError, "digest", history.assess)
                    path.write_bytes(data)
                reference["scores"]["both"]["counts"][BASE] += 1
                self.assertRaisesRegex(ValueError, "controls", history.assess)
