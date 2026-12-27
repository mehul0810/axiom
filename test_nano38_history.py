"""Use frozen public aggregates and synthetic controls. No weights, answers or code execution."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from evals import nano38_history as history
from evals.nano38_history import BASE, KEY, MODELS, archive, shared
from test_nano37_history import EXAMPLE, candidate as baseline_arm, fixture as earlier, grade, historical


def fixture(root, bind):
    previous, prior, rows = earlier(root, bind)
    bind(patch.object(archive, "previous", return_value=({}, prior, None, None)))
    arm = baseline_arm(deepcopy(rows))
    before = archive.split(archive.packets(previous[3]), arm, arm["info"])
    published = archive.score_exercises(before, previous, prior, "first", True, None)
    current = root / "current"
    current.mkdir()
    bind(patch.multiple(history, RUN=current, PIN=root/"new_first", REPORT=root/"new_report"))
    bind(patch.object(history, "previous", return_value=({}, published, None, None)))
    reply = dict(key=KEY, info=dict(weights="next", parent="base", format="roles"), rows=rows)
    return ({}, historical(), {}, before, previous), published, reply


def public_inputs(report):
    count = report["scores"]["categories"]
    cases = [dict(id=str(i)+k, suite=k) for k in count for i in range(count[k]["total"])]
    rows = [dict(id=c["id"], prompt_tokens=8, answer="same") for c in cases]
    outputs = {name: [] for name in history.refs.OLD.PUBLIC}
    outputs["holdout"] = rows
    base, new = deepcopy(outputs), deepcopy(outputs)
    idx = next(i for i, r in enumerate(cases) if r["suite"] == "ifeval")
    base["holdout"][idx]["answer"] = "3.7 change"
    new["holdout"][0]["answer"] = "3.8 change"
    suite = dict(outputs, holdout=cases)
    return suite, rows, base, new


class ReplayTests(TestCase):
    def test_function_diagnostic_uses_last_block_without_execution(self):
        from evals.nano38_syntax import defines_function
        code = "raise AssertionError\ndef f(x): return x"
        fenced = "```py\n" + code + "\n```"
        self.assertTrue(defines_function(code))
        self.assertTrue(defines_function("Explanation\n" + fenced))
        self.assertFalse(defines_function(fenced + "\n```python\nf(x=1)\n```"))
        self.assertFalse(defines_function("def f(x):"))
        self.assertFalse(defines_function("class X:\n def f(self): pass"))

    def test_frozen_labels_hashes_and_both_parents(self):
        past, tasks, controls, first = history.previous()
        self.assertEqual(MODELS, ("nano-3.7", "nano-3.8", "pythia-70m", "smollm2-135m", "qwen35-4b"))
        self.assertEqual(sum(past["scores"][k]["counts"][BASE] for k in history.SETS), 99)
        self.assertEqual(past["retention"]["after"], 1021)
        self.assertEqual(tasks["scores"]["code"]["counts"][BASE], 11)
        self.assertEqual(first["identity"], controls)
        for key in ("PRIOR", "TRUNK"):
            with patch.object(history, key, "0"*64), self.assertRaisesRegex(ValueError, "digest"):
                history.previous()

        import model.nano38 as package
        stamp = controls["model"]
        pin = dict(weights="new", parent=stamp["weights"], baseline=stamp["weights"], base=stamp["parent"])
        stub = SimpleNamespace(verify=lambda: pin, __file__=__file__, PIN=Path(__file__), PLAN=Path(__file__))
        rows, prompts = [], []
        with (patch.multiple(package, runtime=stub, prepare=stub, create=True),
              patch.object(shared.baseline.old, "protocol", return_value=controls["packet"]),
              patch.object(history.public, "digest", side_effect=lambda v:controls["tasks" if v is rows else "prompts"])):
            identity = history.identity(rows, prompts)
            self.assertEqual(identity["models"][BASE], controls["models"][BASE])
            self.assertEqual(identity["model"], dict(weights="new", parent=stamp["weights"]))
            self.assertRaisesRegex(ValueError, "prompts", history.identity, ["other"], prompts)
            for name in ("parent", "base", "baseline"):
                with patch.dict(pin, {name: "changed"}), self.assertRaisesRegex(ValueError, "baseline"):
                    history.identity(rows, prompts)

    def test_prompt_only_exercise_worker(self):
        with patch.object(history.subprocess, "run") as run:
            for prompts in (["q"]*191, [" "]*192, ["x"*4097]*192, [dict(prompt="q", tests="hidden")]*192):
                self.assertRaisesRegex(ValueError, "unlabeled", history.invoke, prompts)
            run.assert_not_called()
            output = dict(model=KEY, identity={}, rows=[dict(index=i) for i in range(1, 193)])
            run.return_value.stdout = json.dumps(output)
            arm = history.invoke(["q"]*192)
            self.assertEqual([r["index"] for r in arm["rows"]], list(range(48))*4)
            self.assertEqual(json.loads(run.call_args.kwargs["input"]), [dict(prompt="q")]*192)
            output["rows"][0]["index"] = 2
            run.return_value.stdout = json.dumps(output)
            self.assertRaisesRegex(ValueError, "Unmatched", history.invoke, ["q"]*192)

    def test_resume_and_seal_then_reject_changed_first_answer(self):
        rows = [dict(id=str(i), prompt=str(i)) for i in range(743)]
        cases = [dict(id=r["id"], answer="", route="language", prompt_tokens=5, finish_reason="stop",
                      generation_tokens=1) for r in rows]
        model = dict(weights="next", parent="base")
        arm = dict(model=KEY, identity=model, cases=cases,
                   metrics=dict(tokens_including_stops=743, generation_seconds=1., peak_mlx_bytes=1))
        with TemporaryDirectory() as root, ExitStack() as stack, redirect_stdout(StringIO()):
            bind = stack.enter_context
            baseline, _, reply = fixture(Path(root), bind)
            stamp = dict(model=model, models={KEY: reply["info"]})
            bind(patch.object(history, "identity", return_value=stamp))
            bind(patch.object(archive, "read", return_value=baseline))
            bind(patch.object(history.prior.repeat.original, "packets", return_value=({"old": rows[:663]}, rows[:663])))
            bind(patch.object(history.prior.transfer, "cases", return_value=rows[663:]))
            gen = bind(patch.object(history.refs.previous.runner, "invoke", return_value=arm))
            seq = bind(patch.object(history, "retention", return_value=historical()))
            bind(patch.object(history, "invoke", side_effect=[TimeoutError, reply]))
            self.assertRaises(TimeoutError, history.read, True)
            self.assertFalse(history.PIN.exists())
            result = history.read(True)
            self.assertEqual(result, history.read())
            gen.assert_called_once_with(history, rows, KEY)
            seq.assert_called_once()
            self.assertRaises(FileExistsError, history.read, True)
            (history.RUN / "generation.json").write_text("{}")
            self.assertRaisesRegex(ValueError, "digest", history.read)

    def test_exercises_use_only_identical_tests_and_answers(self):
        with TemporaryDirectory() as root, ExitStack() as stack:
            bind = stack.enter_context
            baseline, published, arm = fixture(Path(root), bind)
            groups = history.packets(baseline[3])
            arm["rows"][0]["prompt_tokens"] += 1
            self.assertRaisesRegex(ValueError, "tokenization", history.split, groups, arm, arm["info"])
            arm["rows"][0]["prompt_tokens"] -= 1
            arm["rows"][95]["answer"] = arm["rows"][147]["answer"] = ""
            arm["rows"][144]["answer"] = arm["rows"][168]["answer"] = EXAMPLE
            suites = history.split(groups, arm, arm["info"])
            execute = bind(patch.object(history.old, "execute", return_value=True))
            controls = bind(patch.object(history.old, "grade_code", side_effect=grade))
            args = (suites, baseline, published, "new")
            score = history.score_exercises(*args, True, None)
            self.assertEqual((score["graded"], score["reused"]), (3, 213))
            self.assertEqual(score["scores"]["both"]["counts"][KEY], 1)
            self.assertEqual(score["scores"]["specification"]["raw"]["losses"], 1)
            self.assertEqual(score["retention"]["arithmetic31"]["raw"]["losses"], 1)
            self.assertEqual(score["scores"]["code"]["counts"][MODELS[-1]], 1)
            self.assertEqual(score, history.score_exercises(*args, False, score))
            self.assertEqual((execute.call_count, controls.call_count), (2, 2))
            with patch.dict(published, graded=999), self.assertRaisesRegex(ValueError, "historical"):
                history.score_exercises(*args, False, score)
            modified = deepcopy(suites)
            modified["email"][0][0]["tests"] = "different"
            self.assertRaisesRegex(ValueError, "archived", history.score_exercises,
                                   modified, baseline, published, "new", False, score)
            (history.RUN / "exercise_verdicts.json").write_text("{}")
            self.assertRaisesRegex(ValueError, "digest", history.score_exercises, *args, False, score)


    def test_historical_deltas_and_execution_accounting(self):
        published, _, _, _ = history.previous()
        suites, rows, base, current = public_inputs(published)
        legacy = shared.baseline
        stamp = dict(model={"weights": "frozen"})
        saved = dict(identity=stamp, run=dict(model=legacy.KEY, identity=stamp["model"], cases=rows))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            history.save(path/"generation.json", saved)
            pin = dict(identity=stamp, runs=dict(generation=history.digest(path/"generation.json")))
            history.save(path/"pin", pin)
            with (patch.multiple(legacy, PIN=path/"pin", RUN=path),
                  patch.object(history, "TRUNK", history.digest(path/"pin"))):
                changes = history.response_changes(suites, base, current)
                self.assertEqual(changes[BASE]["total"], 2)
                self.assertEqual(changes[legacy.KEY]["total"], 1)
                self.assertEqual(changes[BASE]["categories"]["ifeval"], 1)
                current["holdout"][0]["prompt_tokens"] += 1
                self.assertRaisesRegex(ValueError, "prompts", history.response_changes, suites, base, current)
                current["holdout"][0]["prompt_tokens"] -= 1
                base["holdout"] = rows
                self.assertRaisesRegex(ValueError, "history", history.response_changes, suites, base, current)
                (path/"generation.json").write_text("{}")
                self.assertRaisesRegex(ValueError, "digest", history.response_changes, suites, base, current)
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            baseline, reference, arm = fixture(Path(tmp), stack.enter_context)
            groups = history.split(history.packets(baseline[3]), arm, arm["info"])
            exercises = history.score_exercises(groups, baseline, reference, "new", True, None)
            history.validate(published, exercises, changes)
            for part in (published, exercises):
                with patch.dict(part, reused=part["reused"]+1), self.assertRaisesRegex(ValueError, "verdict"):
                    history.validate(published, exercises, changes)
            with patch.dict(published, graded=2, reused=228), self.assertRaisesRegex(ValueError, "Unchanged"):
                history.validate(published, exercises, changes)
            fake = deepcopy(changes)
            fake[BASE]["categories"]["humanevalplus"] -= 1
            fake[BASE]["categories"]["repoqa"] += 1
            self.assertRaisesRegex(ValueError, "Contradictory", history.validate, published, exercises, fake)
            with patch.dict(published["scores"]["categories"]["bfcl"]["raw"], gains=1):
                self.assertRaisesRegex(ValueError, "transitions", history.validate, published, exercises, changes)

    def test_public_controls_restore_exact_submissions(self):
        old = ("test", {"id": "a", "tests": [1]}, "same answer")
        changed = ("test", {"id": "a", "tests": [2]}, "same answer")
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            bind = stack.enter_context
            before = ({"x": []}, None, None, None, ({"x": []},))
            bind(patch.object(archive, "RUN", Path(tmp)))
            bind(patch.object(archive, "previous", return_value=({},)))
            bind(patch.object(archive, "public_controls", return_value=({"old": old}, {"old": True})))
            verdicts = bind(patch.object(shared.trial.execution, "verdicts"))
            bind(patch.object(shared.trial, "submissions", return_value={"exact": old, "other": changed}))
            saved = dict(identity=dict(files={}, submissions=history.public.digest({"exact": old, "other": changed}),
                                       pending=history.public.digest({"other": changed})),
                         answers={"other": False}, distinct=1)
            path = Path(tmp)/"public_verdicts.json"
            history.save(path, saved)
            reference = dict(files={}, verdicts=history.digest(path), reused=1, graded=1, distinct=1)
            args = ({"x": []}, {}, before, reference)
            _, votes = history.public_controls(*args)
            self.assertEqual(votes, {"exact": True, "other": False})
            with patch.dict(reference, graded=0), self.assertRaisesRegex(ValueError, "historical"):
                history.public_controls(*args)
            changed[1]["tests"] = [3]
            self.assertRaisesRegex(ValueError, "sandbox", history.public_controls, *args)
            verdicts.assert_not_called()

    def test_reconstruct_without_regrading_and_reject_overwrites(self):
        prior = history.previous()[0]
        suites, _, base, answers = public_inputs(prior)
        items = {str(i): ("test", dict(id=i, tests=[1]), "same") for i in range(230)}
        fresh = dict(items, extra=("test", dict(id=229, tests=[2]), "same"))
        del fresh["229"]
        options = {k: dict(total=0, counts={BASE: 0, KEY: 0}, raw=dict(gains=0, losses=0)) for k in history.SETS}
        options["categories"] = prior["scores"]["categories"]
        result = dict(scores=options, checks=dict(no_lost_successes=True), retention=prior["retention"])
        changes = {k: dict(total=0, categories={n: 0 for n in history.public.SUITES})
                   for k in (BASE, shared.baseline.KEY)}
        for change in changes.values():
            change["total"] = change["categories"]["humanevalplus"] = 1
        with TemporaryDirectory() as tmp, ExitStack() as stack, redirect_stdout(StringIO()) as log:
            bind = stack.enter_context
            baseline, _, arm = fixture(Path(tmp), bind)
            baseline[0].update(base, transfer=[])
            answers["transfer"] = []
            groups = history.split(history.packets(baseline[3]), arm, arm["info"])
            history.PIN.write_text("{}")
            bind(patch.object(history, "files", return_value={}))
            bind(patch.object(history, "read", return_value=(answers, historical(), {}, groups, baseline)))
            bind(patch.object(history.prior.repeat.original, "read", return_value=(suites, {}, None)))
            bind(patch.object(history.prior.transfer, "cases", return_value=[]))
            bind(patch.object(history, "response_changes", return_value=changes))
            bind(patch.object(history, "public_controls", return_value=(items, dict.fromkeys(items, True))))
            bind(patch.object(shared.trial, "submissions", return_value=fresh))
            bind(patch.object(shared.trial, "score", return_value=result))
            bind(patch.object(shared, "transfer", return_value=options["transfer"]))
            verify = bind(patch.object(shared, "verify_prior"))
            bind(patch.object(history.replay.archive, "recovery", return_value={}))
            runner = bind(patch.object(shared.trial.execution, "verdicts", return_value=dict(
                answers={"extra": False}, distinct=1)))
            first = history.assess(True)
            replay = first["replay"]
            self.assertEqual((replay["graded"], replay["reused"]), (1, 229))
            self.assertEqual(first, history.assess())
            self.assertEqual(verify.call_args.kwargs, dict(earlier=archive.BASE, candidate=KEY))
            self.assertRaises(FileExistsError, history.assess, True)
            with patch("sys.argv", ["history"]):
                history.main()
            self.assertIn("Set total nano-3.7 nano-3.8 gains losses", log.getvalue())
            runner.assert_called_once_with({"extra": fresh["extra"]})
            (history.RUN/"public_verdicts.json").write_text("{}")
            self.assertRaisesRegex(ValueError, "digest", history.assess)
