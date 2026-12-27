"""The replay evidence contract is testable without weights, answers, MLX or a sandbox."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evals import nano31_replay as replay
from evals.nano31_replay import BASE, KEY, public, trial


class Nano31Replay(unittest.TestCase):
    def test_only_prompt_tokens_and_language_answers(self):
        row = dict(id="a", prompt="Example")
        with self.assertRaisesRegex(ValueError, "prompt-only"):
            replay.worker.collect(None, [dict(row, tests="private")], KEY)
        stamp = dict(model=dict(weights="candidate", parent="control"))
        answer = dict(id="a", answer="ok", route="language", generation_tokens=3,
                      prompt_tokens=5, finish_reason="stop")
        metrics = dict(tokens_including_stops=3, peak_mlx_bytes=640, generation_seconds=1.0)
        arm = dict(model=KEY, identity=stamp["model"], cases=[answer], metrics=metrics)
        replay.validate([row], arm, stamp)
        for error in (dict(model=BASE), dict(identity=dict(weights="wrong", parent="control")),
                      dict(cases=[dict(answer, id="b")]), dict(cases=[dict(answer, route="reader")]),
                      dict(metrics=dict(metrics, tokens_including_stops=2)),
                      dict(metrics=dict(metrics, generation_seconds=float("nan")))):
            with self.subTest(error=error), self.assertRaises(ValueError):
                replay.validate([row], dict(arm, **error), stamp)

    def test_collection_cannot_retry_or_replace_saved_outputs(self):
        pin = dict(identity={"v": 1}, runs={})
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.assertEqual(replay.once(path, "test", lambda: 42, pin, True), 42)
            for collect in (True, False):
                self.assertEqual(replay.once(path, "test", self.fail, pin, collect), 42)
            with self.assertRaisesRegex(ValueError, "Different replay"):
                replay.once(path, "test", self.fail, dict(pin, identity={"v": 2}), True)
            (path/"test.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                replay.once(path, "test", self.fail, pin, False)

    def test_only_exact_cached_submissions_can_be_reused(self):
        item = ("code", dict(tests=[1]), "ok")
        controls = ({"old": item}, {"old": True})
        pending = {"new": ("code", dict(tests=[2]), "ok")}
        items = dict(pending, same=item)
        identity = dict(files={}, submissions=public.digest(items), pending=public.digest(pending))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "verdicts.json"
            path.write_text(json.dumps(dict(identity=identity, answers=dict(new=False), distinct=1)))
            evidence = dict(verdicts=replay.digest(path))
            votes, result = replay.decisions(path, items, controls, {}, False, evidence)
            self.assertEqual(votes, dict(same=True, new=False))
            self.assertEqual((result["graded"], result["reused"]), (1, 1))
            with self.assertRaisesRegex(ValueError, "Different sandbox"):
                replay.decisions(path, items, controls, {"grader": "changed"}, False, evidence)
            with self.assertRaisesRegex(ValueError, "Different sandbox"):
                replay.decisions(path, dict(items, new=("code", item[1], "other")), controls, {}, False, evidence)
            with self.assertRaisesRegex(ValueError, "Unmatched historical"):
                replay.decisions(path, items, (controls[0], {}), {}, False, evidence)

    def test_reference_counts_and_retention_cannot_shift(self):
        slots = {trial.BASE: 1, trial.KEY: 2, "peer": 3}
        self.assertEqual(replay.names({"counts": slots})["counts"], {BASE: 1, KEY: 2, "peer": 3})
        published = replay.previous()
        self.assertEqual(sum(published["scores"][s]["total"] for s in replay.SETS), 743)
        self.assertEqual(published["retention"]["total"], 2176)
        self.assertEqual(published["retention"]["prose"]["targets"], 36217)

        # Simulate a perfect repeat of the last checkpoint, keeping all raw peer counts.
        result = deepcopy(published)
        def shift(group):
            for field in ("counts", "complete"):
                if field in group:
                    group[field].pop(replay.archive.BASE)
                    group[field][KEY] = group[field][BASE]
            if "tasks" in group:
                for part in group["tasks"].values():
                    shift(part)
                shift(group["mixed"])

        for group in [*(result["scores"][k] for k in replay.SETS), *result["scores"]["categories"].values()]:
            shift(group)
        history = result["retention"]
        for group in (history, history["prose"], *history["groups"].values()):
            group["before"] = group["after"]
        replay.verify_prior(result, published)
        for invalid in [result["scores"]["public"]["counts"], result["scores"]["transfer"]["complete"],
                        result["scores"]["confirm"]["tasks"]["calculation"]["counts"],
                        result["scores"]["categories"]["ifeval"]["counts"]]:
            invalid[BASE] += 1
            with self.assertRaisesRegex(ValueError, "Different baseline"):
                replay.verify_prior(result, published)
            invalid[BASE] -= 1
        history["before"] -= 1
        with self.assertRaisesRegex(ValueError, "Different baseline retention"):
            replay.verify_prior(result, published)

    def test_restored_older_successes_are_separate_from_new_losses(self):
        groups = {s: dict(raw=dict(losses=0, lost_ids=[])) for s in replay.SETS}
        groups["fresh"]["raw"].update(losses=2, lost_ids=["a", "b"])
        lost = {"a": dict(lost_ids=[5]), "b": dict(lost_ids=[5])}
        published = dict(scores=groups, retention=dict(groups=lost))
        tasks = {s: [] for s in replay.SETS}
        tasks["fresh"] = [dict(id=k, suite="instruction", expected=k) for k in "abc"]
        answers = {s: [] for s in replay.SETS}
        answers["fresh"] = [dict(answer=k) for k in ("a", "a", "c")]
        summary = replay.legacy(published, tasks, answers, dict(after={"a": [5], "b": [4]}))
        for metric in ("generated", "sequences"):
            self.assertEqual(summary[metric], dict(previous_losses=2, recovered=1, missing=1))


if __name__ == "__main__":
    unittest.main()
