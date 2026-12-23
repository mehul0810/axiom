import json
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import axiom_resources as resources


class ResourceTests(unittest.TestCase):
    def plan(self, thermal=0, low=False, load=0, active=100, budget=1000, failure=None):
        mx = SimpleNamespace(
            device_info=lambda: {"max_recommended_working_set_size": budget},
            get_active_memory=lambda: active,
        )
        result = SimpleNamespace(stdout=json.dumps([thermal, low]))
        with patch.dict(sys.modules, {"mlx.core": mx}), \
                patch.object(sys, "platform", "darwin"), \
                patch.object(resources.subprocess, "run", return_value=result, side_effect=failure), \
                patch.object(resources.os, "cpu_count", return_value=10), \
                patch.object(resources.os, "getloadavg", return_value=(load, 0, 0), create=True):
            plan = resources.plan_turn(741)
        self.assertEqual(plan.max_tokens, 741)
        return plan

    def test_smaller_chunks_without_truncation_and_recovery(self):
        for case in ({"thermal": 2}, {"thermal": 3}, {"low": True},
                     {"load": 11.5}, {"active": 750}):
            with self.subTest(case=case):
                plan = self.plan(**case)
                self.assertEqual(plan.prefill_step_size, 128)
                self.assertTrue(plan.reason)
        recovered = self.plan(thermal=1, active=749, load=11.49)
        self.assertEqual(recovered.prefill_step_size, 2048)
        self.assertFalse(recovered.reason)
        self.assertNotIn("unknown", recovered.status)

    def test_invalid_readings_do_not_report_healthy(self):
        for thermal in (-1, 4, True, None):
            plan = self.plan(thermal=thermal, low="false", load=float("nan"), budget=0)
            self.assertEqual(plan.status.count("unknown"), 4)
            self.assertEqual(plan.prefill_step_size, 2048)
            self.assertFalse(plan.reason)

    def test_partial_failure_preserves_independent_signals(self):
        for failure in (OSError(), subprocess.TimeoutExpired("probe", 0.35),
                        subprocess.CalledProcessError(1, "probe")):
            plan = self.plan(failure=failure, active=999)
            self.assertEqual(plan.status.count("unknown"), 2)
            self.assertEqual(plan.prefill_step_size, 128)
            self.assertIn("MLX", plan.reason)

    def test_bad_probe_output_and_uninitialized_device(self):
        def unavailable():
            raise RuntimeError("No device")

        with patch.object(sys, "platform", "darwin"), \
                patch.dict(sys.modules, {"mlx.core": SimpleNamespace(device_info=unavailable)}), \
                patch.object(resources.os, "getloadavg", return_value=(True, 0, 0), create=True), \
                patch.object(resources.subprocess, "run", return_value=SimpleNamespace(stdout=b"bad")):
            plan = resources.plan_turn(512)
        self.assertEqual(plan.status.count("unknown"), 4)
        self.assertEqual(plan.prefill_step_size, 2048)

    def test_unavailable_probes_do_not_require_mlx_or_native_process(self):
        with patch.object(sys, "platform", "linux"), \
                patch.dict(sys.modules, {"mlx.core": None}), \
                patch.object(resources.os, "cpu_count", return_value=None), \
                patch.object(resources.subprocess, "run") as native:
            plan = resources.plan_turn(1)
            native.assert_not_called()
        self.assertEqual(plan.status.count("unknown"), 4)
        self.assertEqual(plan.prefill_step_size, 2048)
        self.assertEqual(plan.max_tokens, 1)


if __name__ == "__main__":
    unittest.main()
