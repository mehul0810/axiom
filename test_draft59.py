"""Verify ANE proposals against the same greedy pipeline as stock MLX-LM."""
import os
from subprocess import TimeoutExpired
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from test_speculation58 import Tokens, generate
from axiom.runtime.draft import candidate_features
from axiom.runtime.speculation import _fork_hybrid, ane_stream
from evals.draft_features import training_pairs


class ArraysCache:
    lengths = left_padding = None
    nbytes = 16

    def __init__(self):
        self.cache = [[0], [0]]

    def __deepcopy__(self, memo):
        raise AssertionError("unexpected full copy")


class KVCache:
    nbytes = 32

    def __init__(self):
        self.keys, self.values = [], []
        self.offset = 0


class Hybrid:
    axiom_adaptive_context = True
    axiom_mapped_layers = 8
    model_type = "qwen3_5_moe"

    def make_cache(self):
        self.cache = [ArraysCache(), KVCache()]
        return self.cache

    def __call__(self, inputs, *, cache):
        recurrent, kv = cache
        for token in inputs.ids:
            state = (recurrent.cache[0][0] * 13 + token) % 4099
            recurrent.cache[0][0] = state
            recurrent.cache[1] = [token]
            kv.keys.append(token)
            kv.values.append(state)
            kv.offset += 1
        return kv.keys[-1] % 5 + 1, recurrent.cache[0][0]


class DraftTests(unittest.TestCase):
    prompt = [1, 2, 3, 4, 5, 1, 2, 3, 4, 8, 1, 2, 3, 9, 7, 1, 2, 3]

    def setUp(self):
        self.mx = SimpleNamespace(
            array=Tokens, uint32="uint32", async_eval=Mock(), eval=Mock(),
            get_active_memory=lambda: 10**9, get_memory_limit=lambda: 10**10,
            get_cache_memory=lambda: 0,
        )
        modules = patch.dict(sys.modules, {
            "mlx": SimpleNamespace(core=self.mx), "mlx.core": self.mx,
            "mlx_lm.models.cache": SimpleNamespace(ArraysCache=ArraysCache, KVCache=KVCache),
        })
        modules.start()
        self.addCleanup(modules.stop)

    def compare(self, rank, *, eos=None, prompt=None, limit=5, processors=()):
        target, native = Hybrid(), Hybrid()
        args = eos, prompt or self.prompt
        options = dict(max_tokens=limit, logits_processors=processors)
        expected = list(generate(native, *args, **options))
        actual = list(ane_stream(generate, rank, target, *args, **options))
        self.assertEqual(actual, expected)
        self.assertEqual(vars(target.cache[0]), vars(native.cache[0]))
        self.assertEqual(vars(target.cache[1]), vars(native.cache[1]))
        stats = target.axiom_lookup_stats
        self.assertEqual(stats["proposed"], stats["accepted"] + stats["rejected"])
        self.assertEqual(stats["proposed"], self.mx.async_eval.call_count)
        self.assertEqual(stats["rejected"], self.mx.eval.call_count)
        return stats

    def test_ranker_chooses_older_token_and_target_commits_once(self):
        rank = Mock(return_value=[0, 1])
        stats = self.compare(rank, eos=4)
        rank.assert_called_once_with(list(candidate_features(self.prompt).values()))
        self.assertEqual(stats["accepted"], 1)

    def test_wrong_eos_and_processor_override_cannot_corrupt_recurrent_state(self):
        stats = self.compare(lambda rows: [0, 1], eos=4,
                             processors=[lambda i, token: 9 if i == 0 else token])
        self.assertEqual(stats["rejected"], 1)

    def test_two_successive_misses_stop_scoring(self):
        stats = self.compare(lambda rows: [1, 0])
        self.assertEqual(stats["rejected"], 2)
        self.assertTrue(stats["disabled"])

    def test_threshold_limits_even_all_correct_drafts(self):
        # Each cyclic triple has two possible continuations.
        prompt = [1, 2, 3, 9, 2, 3, 4, 9, 3, 4, 5, 9, 4, 5, 1, 9, 5, 1, 2, 9]
        prompt += [1, 2, 3, 4, 5] * 2
        stats = self.compare(lambda rows: [1, 0], prompt=prompt, limit=35)
        self.assertEqual(stats["accepted"], 16)
        self.assertTrue(stats["disabled"])

    def test_unavailable_or_invalid_scorer_is_disabled_for_rest_of_request(self):
        for failure in (None, [1], [0, 1, 2], [float("nan"), 1], [0, "bad"], RuntimeError(),
                        TimeoutExpired("scorer", 1)):
            with self.subTest(failure=failure):
                rank = Mock(side_effect=[failure])
                stats = self.compare(rank)
                rank.assert_called_once()
                self.assertTrue(stats["disabled"])
                self.assertEqual(stats["proposed"], 0)

    def test_no_proposal_under_pressure_or_when_unambiguous(self):
        rank = Mock()
        self.compare(rank, prompt=[1, 2, 3, 4, 5, 1, 2, 3])
        self.mx.get_active_memory = lambda: 10**10
        self.assertTrue(self.compare(rank)["disabled"])
        rank.assert_not_called()

    def test_incompatible_cache_never_forks(self):
        layers = Hybrid().make_cache()
        self.assertIsNone(_fork_hybrid([object()]))
        layers[0].lengths = [1]
        self.assertIsNone(_fork_hybrid(layers))
        layers[0].lengths = None
        layers[1].nbytes = 128 << 20
        self.assertIsNone(_fork_hybrid(layers))

    def test_cancel_closes_the_verified_stream(self):
        closed = []

        def observe(*args, **kwargs):
            try:
                yield from generate(*args, **kwargs)
            finally:
                closed.append(True)

        model = Hybrid()
        stream = ane_stream(observe, lambda rows: [0, 1], model, None, self.prompt, max_tokens=8)
        self.assertEqual(next(stream).token, 4)
        stream.close()
        self.assertEqual(closed, [True])
        self.assertEqual(model.cache[1].keys, self.prompt + [4])

    def test_unsupported_requests_preserve_stock_generation(self):
        def original(*args, **kwargs):
            yield args, kwargs

        rank, model = Mock(), Hybrid()
        args = model, None, self.prompt
        for options in (dict(prompt_cache=[]), dict(sampler=object()), dict(draft_model=model),
                        dict(max_tokens=2048), dict(stream=object()), dict(kv_bits=4)):
            self.assertEqual(list(ane_stream(original, rank, *args, **options)), [(args, options)])
            self.assertTrue(model.axiom_lookup_stats["disabled"])
        model.axiom_mapped_layers = 7
        self.assertEqual(list(ane_stream(original, rank, *args)), [(args, {})])
        self.assertTrue(model.axiom_lookup_stats["disabled"])
        rank.assert_not_called()


class FeatureTests(unittest.TestCase):
    def test_features_are_bounded_and_invariant_to_token_identity(self):
        prompt = sum(([1, 2, 3, n] for n in range(100, 200)), []) + [1, 2, 3]
        choices = candidate_features(prompt)
        self.assertEqual(len(choices), 16)
        self.assertEqual(list(choices.values()),
                         list(candidate_features([t + 5 for t in prompt]).values()))
        for row in choices.values():
            self.assertEqual(len(row), 4)
            self.assertTrue(all(0 <= x <= 1 for x in row))

    def test_training_is_reproducible_and_held_out_binding_is_recoverable(self):
        pairs = list(training_pairs())
        self.assertEqual(pairs, list(training_pairs()))
        self.assertEqual(set(y for _, y in pairs), {0, 1})
        words = ("Old map marks the red gate. New map marks the blue gate. "
                 "Old map marks the").split()
        choices = candidate_features(words)
        self.assertGreater(choices["red"][0], choices["blue"][0])
        self.assertLess(choices["red"][1], choices["blue"][1])

    @unittest.skipUnless(os.getenv("AXIOM_TEST_MOE_GPU") == "1", "requires installed MLX")
    def test_mlx_cache_handles_share_storage_until_a_write(self):
        import mlx.core as mx
        import numpy as np
        from mlx_lm.models.cache import ArraysCache, KVCache

        recurrent, kv = ArraysCache(2), KVCache()
        recurrent[0], recurrent[1] = mx.ones((1, 4)), mx.zeros((1, 4))
        token = mx.ones((1, 1, 1, 4))
        kv.update_and_fetch(token, token)
        mx.eval(recurrent.state, kv.state)
        state, branch = _fork_hybrid([recurrent, kv])
        for a, b in ((state[0], recurrent[0]), (branch.keys, kv.keys), (branch.values, kv.values)):
            self.assertIsNot(a, b)
            self.assertTrue(np.shares_memory(np.asarray(a), np.asarray(b)))
        state[0][:] = 7
        branch.update_and_fetch(token, token)
        mx.eval(state.state, branch.state)
        self.assertEqual(recurrent[0].tolist(), [[1] * 4])
        self.assertEqual(kv.offset, 1)
        self.assertEqual(kv.keys[0, 0, 1].tolist(), [0] * 4)
        self.assertEqual(branch.keys[0, 0, 1].tolist(), [1] * 4)


if __name__ == "__main__":
    unittest.main()
