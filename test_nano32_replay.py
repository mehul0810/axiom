"""Offline checks for a sealed comparison without loading models or private responses."""
from copy import deepcopy
import unittest

from evals import nano32_replay as replay
from evals.nano32_replay import BASE, KEY, baseline, trial


class Nano32Replay(unittest.TestCase):
    def test_comparison_keeps_peers_and_historical_slots_separate(self):
        tasks = {"public": [], "fresh": []}
        arms = {trial.BASE: {}, trial.KEY: {}, "peer": {"public": ["x"]}}
        stored = deepcopy(arms)
        left = dict(public=["a"], fresh=["b"], transfer=["c"])
        right = dict(public=["d"], fresh=["e"], transfer=["f"])
        pair = replay.matrix(tasks, arms, left, right)
        self.assertEqual(arms, stored)
        self.assertEqual(replay.names(pair), {
            BASE: dict(public=["a"], fresh=["b"]), KEY: dict(public=["d"], fresh=["e"]),
            "peer": arms["peer"]})
        with self.assertRaises(KeyError):
            replay.matrix(tasks, arms, left, dict(public=[]))

    def test_decoder_rejects_hidden_fields_wrong_checkpoint_and_routing(self):
        row = dict(id="a", prompt="Example")
        with self.assertRaisesRegex(ValueError, "prompt-only"):
            replay.worker.collect(None, [dict(row, expected="foo")], KEY)
        stamp = dict(model=dict(weights="candidate", parent="control"))
        case = dict(id="a", answer="ok", route="language", generation_tokens=3,
                    prompt_tokens=5, finish_reason="stop")
        metrics = dict(tokens_including_stops=3, peak_mlx_bytes=640, generation_seconds=1.0)
        arm = dict(model=KEY, identity=stamp["model"], cases=[case], metrics=metrics)
        replay.validate([row], arm, stamp)
        for update in (dict(model=BASE), dict(identity={}), dict(cases=[dict(case, route="math")]),
                       dict(cases=[dict(case, prompt_tokens=True)]),
                       dict(metrics=dict(metrics, generation_seconds=float("inf")))):
            with self.subTest(update=update), self.assertRaises(ValueError):
                replay.validate([row], dict(arm, **update), stamp)

    def test_pinned_reference_totals_and_exact_peer_breakdowns(self):
        published = replay.previous()
        scores = published["scores"]
        self.assertEqual(sum(scores[k]["total"] for k in replay.SETS), 743)
        self.assertEqual(sum(scores[k]["counts"][BASE] for k in replay.SETS), 93)
        self.assertEqual(scores["public"]["total"], 143)
        self.assertEqual(scores["public"]["counts"], {
            baseline.BASE: 1, BASE: 1, "pythia-70m": 0, "smollm2-135m": 4, "qwen35-4b": 91})
        history = published["retention"]
        self.assertEqual((history["total"], history["after"]), (2176, 1027))
        self.assertEqual((history["prose"]["rows"], history["prose"]["targets"]), (331, 36217))

        # Hypothetical unchanged baseline with the older comparison arm removed.
        def repeat(obj):
            if not isinstance(obj, dict):
                return obj
            changed = {k: repeat(v) for k, v in obj.items() if k != baseline.BASE}
            if BASE in changed:
                changed[KEY] = changed[BASE]
            if "before" in changed:
                changed["before"] = changed["after"]
            return changed

        result = repeat(published)
        replay.verify_prior(result, published)
        rows = result["scores"]
        for group, key in [(rows["public"]["counts"], "qwen35-4b"),
                           (rows["fresh"]["complete"], "pythia-70m"),
                           (rows["confirm"]["tasks"]["calculation"]["counts"], "smollm2-135m"),
                           (rows["categories"]["ifeval"]["counts"], BASE),
                           (result["retention"]["prose"], "before"),
                           (rows["transfer"], "total")]:
            value = group[key]
            group[key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay.verify_prior(result, published)
            group[key] = value
        del rows["public"]["counts"][KEY]
        with self.assertRaisesRegex(ValueError, "baseline scores"):
            replay.verify_prior(result, published)


if __name__ == "__main__":
    unittest.main()
