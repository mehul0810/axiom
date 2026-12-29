"""Compiler selection for the same mapped kernels exercised by test_runtime5*."""
import os
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.getenv("AXIOM_TEST_MOE_GPU") == "1" and
                     os.getenv("AXIOM_EXPERT_RESIDENCY") == "adaptive", "requires adaptive Metal")
class MetalCompilerTests(unittest.TestCase):
    def test_compiler_choice_is_stable_without_tensor_allocations(self):
        import mlx.core as mx
        from axiom_resources import model_session
        from axiom.runtime.metal_rows import extension
        from axiom.runtime.scheduling import policy

        self.addCleanup(policy.reset, policy.set(policy.get()))
        with model_session("benchmark"):
            module = extension()
            mx.synchronize()
            before = mx.get_active_memory()
            info = module.metal_info()
            self.assertIs(type(info["metal4_supported"]), bool)
            self.assertEqual(info["submission"], "mlx")
            if not info["metal4_supported"]:
                self.assertIn(info["fallback"], ("macos", "gpu-family"))
            elif os.getenv("AXIOM_METAL4") == "0":
                self.assertEqual(info["fallback"], "disabled")
            else:
                # A compilation failure is a usable fallback in chat, but
                # cannot qualify a supported host as running the new path.
                self.assertEqual(info["fallback"], "", info)
            if info["fallback"]:
                self.assertEqual((info["compiler"], info["msl"]), ("mlx", "mlx-default"))
            else:
                self.assertEqual((info["compiler"], info["msl"]), ("metal4", "4.0"))
            # Switching an active process could keep two pipelines alive.
            with patch.dict(os.environ, AXIOM_METAL4="0" if not info["fallback"] else "1"):
                self.assertEqual(module.metal_info(), info)
            self.assertEqual(mx.get_active_memory(), before)
