"""Exercise verified lookup without requiring MLX or model weights."""
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from axiom.runtime.speculation import lookup_stream


class Tokens:
    def __init__(self, rows, dtype=None):
        self.ids, = rows
        self.shape = (1, len(self.ids))

    def item(self):
        token, = self.ids
        return token


class Target:
    axiom_adaptive_context = True
    model_type = "qwen3_5_moe"

    def make_cache(self):
        # Mutable KV history plus a non-rewindable recurrent state.
        self.cache = [[], [0]]
        return self.cache

    def __call__(self, inputs, *, cache):
        history, state = cache
        for token in inputs.ids:
            history.append(token)
            state[0] = (state[0] * 13 + token) % 4099
        return history[-1] % 5 + 1, state[0]


def generate(model, eos, prompt, *, max_tokens, logits_processors=()):
    """Mirror the pinned generator's chunking and one-token lookahead."""
    cache = model.make_cache()
    for chunk in (prompt[:-2], prompt[-2:-1], prompt[-1:]):
        logits = model(Tokens([chunk]), cache=cache)
    for i in range(max_tokens):
        token, state = logits
        for processor in logits_processors:
            token = processor(i, token)
        logits = model(Tokens([[token]]), cache=cache)
        reason = "stop" if token == eos else "length" if i + 1 == max_tokens else None
        yield SimpleNamespace(token=token, state=state, finish_reason=reason)
        if reason:
            return


class LookupTests(unittest.TestCase):
    prompt = [1, 2, 3, 4, 5, 1, 2, 3]

    def setUp(self):
        self.scheduled = []
        mx = SimpleNamespace(array=Tokens, uint32="uint32", stream=lambda _: nullcontext(),
                             async_eval=lambda *xs: self.scheduled.append(len(xs)))
        modules = patch.dict(sys.modules, {
            "mlx": SimpleNamespace(core=mx), "mlx.core": mx,
            "mlx_lm.generate": SimpleNamespace(generation_stream=object()),
        })
        modules.start()
        self.addCleanup(modules.stop)

    def compare(self, prompt=None, eos=None, limit=6, processors=()):
        target, native = Target(), Target()
        args = eos, prompt or self.prompt
        options = dict(max_tokens=limit, logits_processors=processors)
        expected = list(generate(native, *args, **options))
        actual = list(lookup_stream(generate, target, *args, **options))
        self.assertEqual(actual, expected)
        self.assertEqual(target.cache, native.cache)
        stats = target.axiom_lookup_stats
        self.assertEqual(stats["proposed"], stats["accepted"] + stats["rejected"] + stats["discarded"])
        return stats

    def test_verified_two_token_drafts_and_bounded_final_step(self):
        stats = self.compare(limit=5)
        self.assertEqual(self.scheduled, [2, 2, 1])
        self.assertEqual(stats["proposed"], 5)
        self.assertEqual(stats["accepted"], 5)
        self.assertEqual(stats["rejected"], 0)

    def test_partial_hit_then_processor_overrides_next_token(self):
        stats = self.compare(limit=2, processors=[lambda i, x: 9 if i else x])
        self.assertEqual(stats["accepted"], 1)
        self.assertEqual(stats["rejected"], 1)

    def test_wrong_first_token_discards_all_descendants_and_stops_on_misses(self):
        prompt = [2, 3, 6, 7, 8] + self.prompt
        stats = self.compare(prompt, processors=[lambda i, x: (6, 9)[i] if i < 2 else x])
        self.assertEqual(stats["attempts"], 2)
        self.assertEqual(stats["rejected"], 2)
        self.assertEqual(stats["accepted"], 0)
        self.assertTrue(stats["disabled"])

    def test_eos_never_commits_second_proposal(self):
        stats = self.compare(eos=4)
        self.assertEqual(stats["proposed"], 2)
        self.assertEqual(stats["accepted"], 1)

    def test_draft_eos_cannot_stop_verified_stream(self):
        stats = self.compare(eos=4, limit=3, processors=[lambda i, x: x if i else 9])
        self.assertEqual(stats["rejected"], 1)
        self.assertEqual(stats["discarded"], 1)

    def test_cancel_receives_no_unverified_tokens(self):
        closed = []

        def observe_close(*args, **kwargs):
            try:
                yield from generate(*args, **kwargs)
            finally:
                closed.append(True)

        model = Target()
        stream = lookup_stream(observe_close, model, None, self.prompt, max_tokens=10)
        self.assertEqual(next(stream).token, 4)
        stream.close()
        self.assertEqual(closed, [True])
        self.assertEqual(model.cache[0], self.prompt + [4])
        self.assertEqual(model.axiom_lookup_stats["discarded"], 1)
        self.assertEqual(self.scheduled, [2])

    def test_unsupported_calls_preserve_stock_arguments(self):
        def original(*args, **kwargs):
            yield args, kwargs

        model = Target()
        for options in (dict(max_tokens=-1), dict(max_tokens=2041), dict(sampler=object()),
                        dict(prompt_cache=[]), dict(kv_bits=4), dict(draft_model=Target())):
            args = model, None, self.prompt
            self.assertEqual(list(lookup_stream(original, *args, **options)), [(args, options)])
            self.assertTrue(model.axiom_lookup_stats["disabled"])
        args = object(), None, self.prompt
        self.assertEqual(list(lookup_stream(original, *args)), [(args, {})])
        self.assertFalse(self.scheduled)


if __name__ == "__main__":
    unittest.main()
