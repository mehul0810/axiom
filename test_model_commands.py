"""Exercise command routing with local defaults, synthetic models and no MLX runtime."""

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import axiom_agent as agent
import axiom_chat as chat
import axiom_code as code
import axiom_daemon as daemon
import axiom_models as models
from axiom_tools import execute_tool
import axiom_vision as vision
from evals import model_bench as bench


class ModelCommands(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = io.StringIO()
        self.err = io.StringIO()
        overrides = {role: role + "-default" for role in ("chat", "code", "agent", "vision")}
        self.catalog = self.root / "models.json"
        entries = {key: {"repo": "local/" + key, "max_context": 2048, "capabilities": [role]}
                   for role, key in overrides.items()}
        entries["other"] = {"repo": "local/other", "max_context": 32768, "capabilities": list(overrides)}
        self.catalog.write_text(json.dumps({"default": "other", "models": entries}))
        for key in entries:
            (self.root / key).mkdir()
        defaults = self.root / "defaults.json"
        defaults.write_text(json.dumps(overrides))
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch("axiom_resources.ROOT", self.root))
        stack.enter_context(patch("axiom_resources.memory_sample", return_value=(65, 0)))
        stack.enter_context(patch("axiom_resources._power", return_value=("nominal", False)))
        stack.enter_context(patch("axiom_resources._load", return_value=0))
        stack.enter_context(contextlib.redirect_stdout(self.out))
        stack.enter_context(contextlib.redirect_stderr(self.err))
        stack.enter_context(patch.multiple(models, LOCAL=self.root, DEFAULTS=defaults,
                                           LIBRARY=self.root / "models", MODELS_DIR=self.root / "legacy"))

    def resolve(self, key, *, capability):
        name, spec = models.get_model(key, self.catalog, capability=capability)
        return name, self.root / name, spec

    def test_agent_uses_configured_model_or_override_and_caps_context(self):
        for options, key, limit in [([], "agent-default", 2048), (["--model", "other"], "other", 8192)]:
            with patch.object(sys, "argv", ["agent", str(self.root), "fix", *options]), \
                    patch.object(agent, "resolve_model_path", self.resolve), \
                    patch.object(agent, "load_backend", return_value=(None,) * 4) as load, \
                    patch.object(agent, "agent", return_value=0) as run:
                self.assertEqual(agent.main(), 0)
                load.assert_called_once_with(self.root / key, "gpu")
                self.assertEqual(run.call_args.kwargs["context_limit"], limit)
        tok = Mock()
        tok.apply_chat_template.return_value = [0] * 1900
        with self.assertRaisesRegex(ValueError, "2,048-token"):
            agent.make_prompt(tok, "fix", [], context_limit=2048)

    def test_agent_rejects_incompatible_model_before_checkout(self):
        args = ["agent", str(self.root), "fix", "--model", "vision-default", "--worktree", "new"]
        with patch.object(sys, "argv", args), patch.object(agent, "resolve_model_path", self.resolve), \
                patch.object(agent, "create_agent_worktree") as checkout, patch.object(agent, "load_backend") as load:
            self.assertEqual(agent.main(), 2)
            checkout.assert_not_called()
            load.assert_not_called()

    def test_code_checks_smaller_model_and_existing_command_ceiling(self):
        (self.root / "a.py").write_text("x = 1\n")
        for options, key, limit in [([], "code-default", 2048), (["--model", "other"], "other", 8192)]:
            tok = Mock()
            tok.apply_chat_template.return_value = [0] * (limit - 1)
            stream = Mock()
            args = ["code", str(self.root), "a.py", "fix", *options]
            with patch.object(sys, "argv", args), patch.object(models, "resolve_model_path", self.resolve), \
                    patch("axiom.runtime.backend.make_mlx_backend", return_value=(lambda: (None, tok), None, stream)) as backend:
                self.assertEqual(code.main(), 2)
                backend.assert_called_once_with(self.root / key, device="gpu")
                self.assertIn(f"{limit}-token", self.err.getvalue())
                stream.assert_not_called()

    def test_chat_lists_roles_and_switches_only_to_compatible_models(self):
        args = ["chat", "--project", str(self.root)]
        rows = [dict(key="chat-default", repo="local/chat-default", defaults=["chat"],
                     installed=True, capabilities=["chat"], approx_gb=2.1, active_params="3B"),
                dict(key="new", repo="local/new", defaults=[], installed=False, capabilities=["image"])]
        inputs = ["/models", "/model vision-default", "/model other", "/model other", "/quit"]
        load = Mock()
        with patch.object(sys, "argv", args), patch.object(chat, "THREADS_DB", self.root / "threads.db"), \
                patch.object(Path, "cwd", return_value=self.root), \
                patch.object(chat, "resolve_model_path", self.resolve), patch.object(chat, "list_models", return_value=rows), \
                patch.object(chat, "make_mlx_backend", return_value=(load, None, None)) as backend, \
                patch.object(chat, "_read_input", side_effect=inputs):
            self.assertEqual(chat.main(), 0)
            self.assertEqual(backend.call_count, 2)
            backend.assert_called_with(self.root / "other", device="gpu")
            load.assert_not_called()
        output = self.out.getvalue()
        for snippet in ("* chat-default  [installed]", "default for: chat", "~2.1 GB, 3B", "new  [not installed]  image",
                        "Could not select model", "Selected other for the next message", "Already using other"):
            self.assertIn(snippet, output)

    def test_shared_chat_offers_resume_without_changing_server(self):
        generate = Mock(_axiom_daemon=True)
        with patch.object(chat, "resolve_model_path", self.resolve), \
                patch.object(chat, "_read_input", side_effect=["/model other", "/quit"]):
            self.assertEqual(chat.chat(None, Mock(), generate, 128, model_key="chat-default"), 0)
        generate.assert_not_called()
        self.assertIn("Still using chat-default", self.out.getvalue())
        self.assertIn("chat --model other", self.out.getvalue())

    def test_daemon_and_benchmark_use_chat_and_code_limits(self):
        tok = Mock()
        tok.apply_chat_template.return_value = [0] * 2000
        release, stream = Mock(), Mock()
        backend = (lambda: (object(), tok), release, stream)
        with patch.object(sys, "argv", ["daemon"]), patch.object(models, "resolve_model_path", self.resolve), \
                patch("axiom.runtime.backend.make_mlx_backend", return_value=backend) as load, \
                patch("axiom.runtime.backend.make_repetition_processors"), patch.object(daemon, "SharedModelServer") as serve:
            self.assertEqual(daemon.main(), 0)
            load.assert_called_once_with(self.root / "chat-default", device="gpu")
            generate = serve.call_args.kwargs["stream_generator"]
            with self.assertRaisesRegex(ValueError, "context"):
                list(generate(None, tok, [], 100))
        with patch.object(bench, "resolve_model_path", self.resolve), patch.object(bench, "model_session"), \
                patch.object(bench, "make_mlx_backend", return_value=backend) as load, \
                patch.object(bench, "make_repetition_processors"), patch.object(bench, "TASKS", bench.TASKS[:1]):
            self.assertEqual(bench.run_model_bench(), 1)
            load.assert_called_once_with(self.root / "code-default", device="gpu")
            release.assert_called_once()
        stream.assert_not_called()

    def test_chat_image_tool_uses_vision_default_and_cli_can_override(self):
        image = self.root / "image.png"
        image.write_bytes(b"fixture")
        call = {"tool": "inspect_image", "path": image.name, "prompt": "describe", "model": "other"}
        result = SimpleNamespace(returncode=0, stdout="description\n")
        args = ["vision", str(image), "describe", "--model", "other"]
        with patch.object(sys, "argv", args), patch.object(models, "resolve_model_path", self.resolve), \
                patch.dict(os.environ, AXIOM_VISION_PYTHON="/fixture/python"), \
                patch.object(vision.subprocess, "run", return_value=result) as run:
            self.assertEqual(execute_tool(call, self.root), {"ok": True, "output": "description"})
            self.assertEqual(vision.main(), 0)
            self.assertFalse(vision.inspect_image(image, "describe", model_id="code-default")[0])
            self.assertEqual(run.call_count, 2)
            for invocation, key in zip(run.call_args_list, ["vision-default", "other"]):
                self.assertEqual(invocation.args[0][:2], ["/fixture/python", "-I"])
                request = json.loads(invocation.kwargs["input"])
                self.assertEqual(request["model"], str(self.root / key))
                self.assertEqual(request["image"], str(image))

    def test_vision_worker_is_offline_and_counts_expanded_image_tokens(self):
        model = SimpleNamespace(config=SimpleNamespace(model_type="fixture"))
        load = Mock(return_value=(model, "processor"))
        generate = Mock(return_value=SimpleNamespace(text="fixture response"))
        template = Mock(return_value="formatted")
        prepare = Mock(side_effect=lambda *a, **k: dict(input_ids=SimpleNamespace(size=2000), pixel_values="pixels"))
        modules = {"mlx_vlm": SimpleNamespace(load=load, generate=generate),
                   "mlx_vlm.prompt_utils": SimpleNamespace(apply_chat_template=template),
                   "mlx_vlm.utils": SimpleNamespace(prepare_inputs=prepare, should_add_special_tokens=Mock())}
        request = dict(model=str(self.root), image="example.png", prompt="question", context=2048, max_tokens=48)
        with patch.dict(sys.modules, modules), patch.dict(os.environ, HF_HUB_OFFLINE="0"), \
                patch.object(sys, "path", sys.path.copy()):
            with patch.object(sys, "stdin", io.StringIO(json.dumps(request))):
                vision._worker()
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            load.assert_called_once_with(str(self.root), local_files_only=True, trust_remote_code=False)
            self.assertEqual(template.call_args.kwargs["num_images"], 1)
            self.assertEqual(generate.call_args.kwargs["pixel_values"], "pixels")
            self.assertIn("fixture response", self.out.getvalue())
            request["max_tokens"] += 1
            with patch.object(sys, "stdin", io.StringIO(json.dumps(request))), self.assertRaisesRegex(ValueError, "context"):
                vision._worker()
            generate.assert_called_once()
