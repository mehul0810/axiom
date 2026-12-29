"""5.7 acceptance uses a single, uninterrupted and output-identical run."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from axiom.runtime.backend import buffered_decode
from axiom.runtime.metal_rows import direct_prefill

from evals.open_compare import meets_57_target, prefill_observed, recurrent_observed


class TargetTests(unittest.TestCase):
    def test_prefill_kernel_boundary(self):
        for n in (0, 7, 128, 129, 512):
            self.assertFalse(direct_prefill(n * 8))
        for n in (8, 31, 64, 96, 127):
            self.assertTrue(direct_prefill(n * 8))
        self.assertFalse(direct_prefill(65))

    def test_all_eligible_prefills_required(self):
        stats = dict(metal_calls=1000, direct_calls=600)
        report = dict(schedule=stats, mapped_layers=8,
                      rows=[dict(prompt_tokens=n, step=128) for n in (8, 9, 128, 129, 137)])
        for count in (None, 0, 8, 16, 32):
            stats["prefill_calls"] = count
            self.assertFalse(prefill_observed(report))
        stats["prefill_calls"] = 24
        self.assertTrue(prefill_observed(report))

    def test_compiled_steps(self):
        for layers, width in ((7, 25), (8, 24)):
            report = dict(mapped_layers=layers, rows=[dict(generation_tokens=4)], schedule={})
            self.assertFalse(recurrent_observed(report))
            for count in (0, width, 3 * width + 1, True):
                report["schedule"]["recurrent_calls"] = count
                self.assertFalse(recurrent_observed(report))
            report["schedule"]["recurrent_calls"] = 3 * width
            self.assertTrue(recurrent_observed(report))

    def test_joint_threshold(self):
        result = dict(metal=True, direct=True, fused_prefill=True, recurrent=True, count=70,
                      median_decode_tps=85, peak_mlx_bytes=16 * 2**30 - 1,
                      minimum_span_s=125, system_swap=dict(continuous=True, span_s=125, growth_mib=0),
                      first_token_s=30, reference_first_token_s=40,
                      generation_seconds=114, reference_generation_s=130,
                      changed_mlx_outputs=[])
        self.assertTrue(meets_57_target(result))
        for key, bad in (("median_decode_tps", 84.99), ("peak_mlx_bytes", 16 * 2**30),
                         ("fused_prefill", False), ("recurrent", False), ("first_token_s", 40), ("generation_seconds", 130),
                         ("count", 69), ("changed_mlx_outputs", ["changed"]),
                         ("system_swap", dict(continuous=False, span_s=200, growth_mib=0)),
                         ("system_swap", dict(continuous=True, span_s=200, growth_mib=1))):
            with self.subTest(key=key):
                self.assertFalse(meets_57_target({**result, key: bad}))


@unittest.skipUnless(os.getenv("AXIOM_TEST_MOE_GPU") == "1" and
                     os.getenv("AXIOM_EXPERT_RESIDENCY") == "adaptive", "requires 35B Metal")
class PromptTests(unittest.TestCase):
    def test_decode_scope_and_cleanup(self):
        import mlx.core as mx

        ops, mb = "MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER"

        def read():
            return tuple(mx.config.get(key, 50) for key in (ops, mb))

        def tokens():
            try:
                yield read()
                yield read()
                raise ValueError("decode failed")
            finally:
                closed.append(True)

        with patch.dict(os.environ), mx.config.scoped_update(**{ops: 50, mb: 50}):
            os.environ.pop(ops, None)
            os.environ.pop(mb, None)
            closed = []
            stream = buffered_decode(mx, tokens())
            self.assertEqual(next(stream), (50, 50))
            self.assertEqual(next(stream), (1024, 1024))
            self.assertEqual(read(), (50, 50))
            with self.assertRaisesRegex(ValueError, "decode failed"):
                next(stream)
            self.assertEqual(read(), (50, 50))
            self.assertEqual(len(closed), 1)
            with mx.config.scoped_update(**{ops: 64}):
                os.environ[mb] = "50"
                stream = buffered_decode(mx, tokens())
                self.assertEqual(next(stream), (64, 50))
                self.assertEqual(next(stream), (64, 50))
                stream.close()
                self.assertEqual(read(), (64, 50))
                self.assertEqual(len(closed), 2)

    def test_sorted_projection_bytes_and_guards(self):
        import mlx.core as mx
        from axiom.runtime.residency import ExpertStore
        from axiom.runtime.metal_rows import extension
        from axiom_models import resolve_model_path
        from axiom_resources import model_session

        _, path, _ = resolve_model_path("qwen35-35b-a3b", capability="chat")
        with model_session("benchmark"):
            store = ExpertStore(path, metal=True)
            offsets = [off for name in ("gate", "up", "down") for off in store.arrays(39, name)]
            bank = extension().Rows(store.file.fileno(), offsets)
            staged = store.layer(39, dict(expert_calls=0, expert_rows=0))
            for tokens in (8, 32, 64, 96, 127):
                count = tokens * 8
                ids = mx.sort((mx.arange(count, dtype=mx.uint32) * 31) % 256)
                reference = staged(ids, True)
                for pair, width in ((True, 2048), (False, 512)):
                    x = mx.random.normal((count, 1, width), dtype=mx.bfloat16,
                                         key=mx.random.key(tokens + width))
                    a, b = reference(x, pair), bank.prefill(ids, x)
                    self.assertTrue(mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item(), tokens)
            for count in (0, 56, 65, 1024):
                with self.assertRaises(ValueError):
                    bank.prefill(mx.zeros((count,), mx.uint32), mx.zeros((count, 1, 512), mx.bfloat16))
            for shape in ((64, 512), (64, 2, 512), (64, 1, 128), (80, 1, 512)):
                with self.assertRaises(ValueError):
                    bank.prefill(mx.zeros((64,), mx.uint32), mx.zeros(shape, mx.bfloat16))
