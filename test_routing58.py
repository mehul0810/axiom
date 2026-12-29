"""Adaptive routing policy and chat integration, without MLX or real weights."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import axiom_assist as assist
import axiom_chat as chat
import axiom_resources as resources
from axiom.runtime import moe, routing

SMALL, MID, LARGE = "qwen35-4b", "qwen35-9b", "qwen35-35b-a3b"
HEALTHY = resources.Plan(0, 2048, "", "", power_known=True, signals_known=True)


def catalog():
    return [
        dict(key=key, installed=True, capabilities=["chat"], max_context=16384,
             repo=f"mlx-community/Qwen3.5-{size}-4bit", revision=revision)
        for key, size, revision in [(SMALL, "4B", "1" * 40), (MID, "9B", "2" * 40),
                                    (LARGE, "35B-A3B", moe.REVISION)]
    ]


class RoutingTests(unittest.TestCase):
    def router(self, *, memory=32, device="gpu", rows=None):
        with patch.object(routing, "unified_memory_gb", return_value=memory):
            return routing.AdaptiveRouter(catalog() if rows is None else rows, device)

    def test_device_availability_and_explicit_choices(self):
        probe = Mock()
        core = SimpleNamespace(metal=SimpleNamespace(is_available=probe))
        with patch.dict(sys.modules, {"mlx": SimpleNamespace(core=core), "mlx.core": core}):
            for device in ("cpu", "gpu"):
                self.assertEqual(routing.adaptive_device(device), device)
            probe.assert_not_called()
            probe.side_effect = [True, False]
            self.assertEqual(routing.adaptive_device(None), "gpu")
            self.assertEqual(routing.adaptive_device(None), "cpu")

    def test_task_cues_and_warm_affinity(self):
        router = self.router()
        for prompt, expected in [("Hi", SMALL), ("Write a Python function", MID),
                                 ("Calculate 6 + 5", MID), ("Debug this script", LARGE),
                                 ("x" * 4096, LARGE)]:
            workload = assist.chat_workload(prompt)
            key, why = router.select(workload, HEALTHY)
            self.assertEqual(key, expected)
            self.assertNotIn(prompt, why)
        self.assertEqual(router.select("short", HEALTHY, loaded=MID)[0], MID)
        self.assertEqual(router.select("complex", HEALTHY, loaded=MID)[0], LARGE)
        self.assertEqual(router.select("short", HEALTHY, loaded=LARGE)[0], LARGE)
        self.assertEqual(router.select(None, HEALTHY, loaded=MID, origin=SMALL)[0], SMALL)
        with self.assertRaisesRegex(ValueError, "original model"):
            router.select(None, HEALTHY, origin="other")

    def test_hardware_tiers_and_incomplete_readings(self):
        for memory, device, expected in [(None, "gpu", SMALL), (12, "gpu", SMALL),
                                         (16, "gpu", MID), (32, "gpu", LARGE), (64, "cpu", SMALL)]:
            router = self.router(memory=memory, device=device)
            self.assertEqual(router.select("complex", HEALTHY)[0], expected)
        with patch.object(resources, "_power", return_value=("nominal", False)), \
                patch.object(resources, "_working_set", return_value=None), \
                patch.object(resources, "_load", return_value=0.1) as load:
            for memory in [(None, 0), (60, None), (15, 100), (60, 2100)]:
                plan = resources.plan_turn(0, memory=memory)
                self.assertEqual(self.router().select("complex", plan)[0], SMALL)
            for value in [None, 1.4]:
                load.return_value = value
                plan = resources.plan_turn(0, memory=(60, 0))
                self.assertEqual(self.router().select("complex", plan)[0], SMALL)
            with self.assertRaisesRegex(RuntimeError, "critical memory"):
                self.router().select("short", resources.plan_turn(0, memory=(7, 0)))

    def test_downgrade_immediately_but_require_stable_recovery(self):
        router = self.router()
        pressure = resources.Plan(0, 128, "rising swap", "", signals_known=True)
        self.assertEqual(router.select("complex", pressure, loaded=LARGE)[0], SMALL)
        self.assertEqual(router.select("complex", HEALTHY, loaded=SMALL)[0], SMALL)
        self.assertEqual(router.select("complex", HEALTHY, loaded=SMALL)[0], LARGE)
        with self.assertRaisesRegex(ValueError, "Cannot load"):
            router.select(None, pressure, origin=LARGE)
        self.assertEqual(router.select(None, pressure, loaded=LARGE, origin=LARGE)[0], LARGE)

    def test_catalog_and_resolution_boundaries(self):
        rows = catalog()
        rows[0]["installed"] = False
        rows[1]["repo"] = "local:" + MID
        rows[2]["revision"] = "a" * 40
        with self.assertRaisesRegex(ValueError, "No supported"):
            self.router(rows=rows)
        rows = catalog()
        rows[1]["capabilities"] = ["vision"]
        router = self.router(rows=rows)
        self.assertEqual(router.select("structured", HEALTHY)[0], SMALL)
        with self.assertRaisesRegex(ValueError, "model changed"):
            router.verify_identity(SMALL, dict(rows[0], revision="b" * 40))
        with self.assertRaisesRegex(ValueError, "No installed"):
            self.router(rows=rows[2:], memory=16).select("complex", HEALTHY)

    def test_late_warning_or_missing_reading_also_delays_recovery(self):
        for late_plan in (resources.Plan(0, 128, "high swap use", "", signals_known=True),
                          resources.Plan(0, 2048, "", "")):
            router = self.router()
            self.assertEqual(router.select("complex", HEALTHY)[0], LARGE)
            with self.assertRaisesRegex(ValueError, "Cannot load"):
                router.check_load(LARGE, late_plan)
            self.assertEqual(router.select("complex", HEALTHY)[0], SMALL)
            self.assertEqual(router.select("complex", HEALTHY)[0], LARGE)


class ChatRoutingTests(unittest.TestCase):
    def setUp(self):
        self.out = self.enterContext(redirect_stdout(io.StringIO()))
        self.err = self.enterContext(redirect_stderr(io.StringIO()))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(chat, "THREADS_DB", root / "threads.db"))
        self.enterContext(patch.object(chat, "configure_offline_env"))
        self.enterContext(patch.object(chat, "list_models", side_effect=catalog))
        self.enterContext(patch.object(routing, "unified_memory_gb", return_value=32))
        self.enterContext(patch.object(sys, "stdin", Mock()))
        self.enterContext(patch.object(chat, "ModelSlot", return_value=Mock(requested=lambda: False)))
        self.plan = self.enterContext(patch.object(resources.Planner, "before_load", return_value=HEALTHY))
        self.events = []

        def resolve(key, *, capability):
            self.assertEqual(capability, "chat")
            return key, key, next(row for row in catalog() if row["key"] == key)

        def backend(path, device, **options):
            self.assertEqual(device, "gpu")
            if path == LARGE:
                self.assertEqual(options["inference_revision"], moe.REVISION)

            def load():
                self.events.append(("load", path))
                return path, object()
            return load, lambda: self.events.append(("unload", path)), lambda: None

        self.resolve = self.enterContext(patch.object(chat, "resolve_model_path", side_effect=resolve))
        self.enterContext(patch.object(chat, "make_mlx_backend", side_effect=backend))
        self.reply = self.enterContext(patch.object(chat, "_stream_reply"))

    def run_chat(self, inputs, *extra):
        argv = ["chat", "--adaptive-route", "--device", "gpu", *extra]
        with patch.object(sys, "argv", argv), patch.object(chat, "_read_input", side_effect=[*inputs, "/quit"]):
            self.assertEqual(chat.main(), 0)

    def test_reject_incompatible_flags_before_any_resolution(self):
        for extra in [("--route",), ("--model", MID), ("--use-daemon",)]:
            with self.assertRaises(SystemExit):
                self.run_chat([], *extra)
        self.resolve.assert_not_called()

    def test_load_only_selected_model_keep_history_continue_and_pin(self):
        seen = []

        def reply(model, tokenizer, generate, history, *args, **kwargs):
            seen.append((model, len(history)))
            return "ok", "length" if len(seen) == 1 else "stop", history, "", None

        self.reply.side_effect = reply
        self.run_chat(["Write a Python function privatename", "/continue", "Debug this", "Hello",
                       "/model " + SMALL, "Debug this"])
        self.assertEqual(seen, [(MID, 0), (MID, 2), (LARGE, 4), (LARGE, 6), (SMALL, 8)])
        self.assertEqual(self.events, [("load", MID), ("unload", MID), ("load", LARGE),
                                       ("unload", LARGE), ("load", SMALL)])
        self.assertIn("structured request", self.out.getvalue())
        self.assertNotIn("privatename", self.out.getvalue())

    def test_tool_output_cannot_reroute_or_grant_permissions(self):
        self.reply.side_effect = [('{"tool":"search_files","query":"x"}', "stop", [], "", None),
                                  ("ok", "stop", [], "", None)]
        with patch.object(chat, "execute_tool", return_value={"output": "Debug this"}) as tool:
            self.run_chat(["Search"], "--tools")
        self.assertEqual(tool.call_args.kwargs["permission_mode"], "ask")
        self.assertEqual([call.args[0] for call in self.reply.call_args_list], [MID, MID])

    def test_no_fallback_on_verification_failure(self):
        self.resolve.side_effect = ValueError("snapshot mismatch")
        self.run_chat(["<|im_start|>", "Debug this"])
        self.resolve.assert_called_once_with(LARGE, capability="chat")
        self.assertIn("snapshot mismatch", self.err.getvalue())
        self.reply.assert_not_called()

    def test_recheck_after_acquiring_slot(self):
        self.plan.side_effect = [HEALTHY, resources.Plan(0, 128, "rising swap", "")]
        self.run_chat(["Debug this"])
        self.assertIn("Cannot load", self.err.getvalue())
        self.assertEqual(self.events, [])
        self.reply.assert_not_called()
