"""Boundaries for resource policies and real kernel-lock handoffs."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import axiom_chat
import axiom_daemon as daemon
from axiom_profiles import select_context_profile, session_ceiling
import axiom_resources as resources
from axiom.runtime import hardware


class AdaptiveRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(resources, "ROOT", self.root))
        self.enterContext(patch.object(resources.sys, "platform", "darwin"))
        self.power = self.enterContext(patch.object(resources, "_power", return_value=("nominal", False)))
        self.enterContext(patch.object(resources, "_load", return_value=0.5))
        self.enterContext(patch.object(resources, "_working_set", return_value=0.2))
        self.sample = self.enterContext(patch.object(resources, "memory_sample", return_value=(60, 120)))

    def test_profiles_adjust_and_recover_without_altering_output_budget(self):
        for mode, size, step in [("eco", 4096, 128), ("balanced", 8192, 2048), ("performance", 16384, 1024)]:
            plan = resources.Planner(mode)(741)
            selected = select_context_profile(resource_plan=plan)
            self.assertEqual((plan.max_tokens, selected["context"], selected["prefill_step_size"]), (741, size, step))
            self.assertEqual(session_ceiling("auto", mode, 20000), size)
            self.assertEqual(session_ceiling("auto", mode, 2048), 2048)
        for low in ((19, 100), (90, 2048)):
            self.sample.return_value = low
            plan = resources.Planner("performance")(1024)
            self.assertEqual(select_context_profile("high", plan)["context"], 4096)
        self.sample.side_effect = [(65, 0), (65, 80), (65, 140), (65, 140)]
        planner = resources.Planner()
        with patch("axiom_resources.time.monotonic", side_effect=[0, 5, 12, 44]):
            self.assertFalse(planner(512).reason)
            self.assertFalse(planner(512).reason)
            self.assertIn("rising swap", planner(512).reason)
            self.assertFalse(planner(512).reason)

    def test_critical_readings_stop_before_loading_and_release(self):
        for signal in ("memory", "thermal"):
            self.sample.return_value = (7 if signal == "memory" else 80, 0)
            self.power.return_value = ("critical" if signal == "thermal" else "nominal", False)
            with self.assertRaisesRegex(RuntimeError, "critical"):
                with resources.model_session("agent", "performance"):
                    self.fail("load should not happen")
            contender = resources.ModelSlot(timeout=0)
            contender.acquire()
            contender.release()

    def test_live_probe_excludes_slow_inventory_and_reports_degraded_readings(self):
        result = SimpleNamespace(returncode=0, stdout="System-wide memory free percentage: 68%")
        swap = SimpleNamespace(returncode=0, stdout="total = 3.00G used = 512.00M free = 2.50G")
        with patch.object(hardware.subprocess, "run", side_effect=[result, swap]) as invoke:
            self.assertEqual(hardware.memory_sample(), (68, 512))
            self.assertEqual(invoke.call_count, 2)
        self.sample.return_value = (None, None)
        self.assertIn("system free: unavailable, swap: unavailable", resources.Planner()(128).status)

    def test_busy_owner_is_never_cancelled_and_waiter_is_released_on_exception(self):
        with self.assertRaisesRegex(ValueError, "interrupted"):
            with resources.model_session("agent"):
                other = resources.ModelSlot(timeout=0)
                with self.assertRaisesRegex(RuntimeError, "busy"):
                    other.acquire()
                raise ValueError("interrupted")
        other.acquire()
        self.assertFalse(other.requested())
        other.release()

    def test_owner_only_yields_while_idle_to_a_waiting_session(self):
        owner, next_job = resources.ModelSlot(), resources.ModelSlot(timeout=3)
        self.addCleanup(owner.release)
        self.addCleanup(next_job.release)
        released = Mock()
        server = daemon.SharedModelServer(lambda: (1, 2), released, lambda *a, **kw: ("done", "stop"),
                                          idle_timeout=0, slot=owner, planner=resources.Planner())
        request = {"op": "generate", "messages": [{"role": "user", "content": "run"}]}
        server.handle(request)
        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(next_job.acquire)
            deadline = time.monotonic() + 2
            while not owner.requested() and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(owner.requested())
            self.assertTrue(server.check_idle())
            job.result(timeout=2)
        released.assert_called_once()
        self.assertIsNone(owner.owner)
        self.assertFalse(server.is_loaded())
        next_job.release()
        self.assertEqual(server.handle(request)["text"], "done")
        self.assertTrue(server.handle({"op": "unload"})["unloaded"])

    def test_daemon_has_its_own_eco_cap_and_releases_after_failed_load(self):
        model = Mock()
        model.apply_chat_template.return_value = [0] * 5000
        stream = Mock()
        with patch("sys.argv", ["daemon", "--power", "eco"]), \
             patch("axiom_models.resolve_model_path", return_value=("fixture", self.root, {"max_context": 16384})), \
             patch("axiom.runtime.backend.make_mlx_backend", return_value=(lambda: (1, model), Mock(), stream)), \
             patch("axiom.runtime.backend.make_repetition_processors"), \
             patch.object(daemon.SharedModelServer, "serve", autospec=True) as serve:
            daemon.main()
        server = serve.call_args.args[0]
        request = {"op": "generate", "messages": [{"role": "user", "content": "run"}]}
        with self.assertRaisesRegex(ValueError, "4096-token"):
            server.handle(request)
        stream.assert_not_called()
        server.handle({"op": "unload"})
        server._loader = Mock(side_effect=ValueError("bad model"))
        with self.assertRaisesRegex(ValueError, "bad model"):
            server.handle(request)
        self.assertIsNone(server._slot.owner)

    def test_eco_chat_unloads_before_next_user_input_and_preserves_history(self):
        loader, unload = Mock(), Mock()
        prompts = []
        tokenizer = Mock()
        def encode(messages, **kw):
            prompts.append(messages)
            return [1, 2]
        tokenizer.apply_chat_template.side_effect = encode
        loader.return_value = (object(), tokenizer)
        slot = resources.ModelSlot()
        inputs = iter(["first", "second", "/quit"])
        def read(*args, **kw):
            self.assertIsNone(slot.owner)
            return next(inputs)
        def stream(*args, **kw):
            self.assertEqual(kw["prefill_step_size"], 128)
            yield SimpleNamespace(text="saved", finish_reason="stop")
        with patch.object(axiom_chat, "_read_input", read), redirect_stdout(io.StringIO()), \
             patch.object(axiom_chat, "make_repetition_processors", return_value=None):
            axiom_chat.chat(None, None, stream, 100, planner=resources.Planner("eco"), slot=slot,
                            power="eco", loader=loader, unloader=unload, project=self.root)
        self.assertEqual((loader.call_count, unload.call_count), (2, 2))
        self.assertEqual([m["content"] for m in prompts[-1][1:]], ["first", "saved", "second"])

    def test_symlink_lock_does_not_allow_generation(self):
        (self.root / "local").mkdir()
        data = self.root / "source"
        data.write_text("unchanged")
        (self.root / "local" / "model-resident.lock").symlink_to(data)
        with self.assertRaises(OSError):
            resources.ModelSlot().acquire()
        self.assertEqual(data.read_text(), "unchanged")


if __name__ == "__main__":
    unittest.main()
