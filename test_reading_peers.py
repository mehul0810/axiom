"""CPU-only reading adapter checks with synthetic tokenizers, logits and streams."""
from contextlib import ExitStack
import json
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from evals import reading_peers as peers


class ReadingPeers(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.mx = Mock(array=lambda ids: tuple(ids))
        self.model = Mock()
        self.steps = Mock()
        self.chat = SimpleNamespace(
            _tokenizer=SimpleNamespace(apply_chat_template=lambda sanitize_control_tokens=False: None),
            _chat_template=None, apply_chat_template=Mock(return_value=[1, 8, 2]),
            eos_token_ids={90, 91}, encode=Mock(return_value=[7, 8]), decode=Mock(return_value="raw"))
        self.loader = Mock(return_value=(self.model, self.chat))
        stack.enter_context(patch.dict(os.environ))
        stack.enter_context(patch.dict(sys.modules, {
            "mlx_lm": SimpleNamespace(load=self.loader),
            "mlx_lm.generate": SimpleNamespace(generate_step=self.steps),
        }))
        stack.enter_context(patch.object(peers, "version", return_value="test"))
        self.base = stack.enter_context(patch.object(peers.nano29_peers, "_load"))
        self.plain = Mock()
        self.plain.encode.return_value.ids = [3, 4]
        self.plain.decode.return_value = " raw\n"
        self.base.return_value = (self.model, self.plain, 0,
                                  dict(revision="base", format="plain", weights="sha", max_tokens=384))
        self.spec = dict(repo="local", revision="pinned", pinned_eval=True, max_context=2048)
        self.resolve = stack.enter_context(patch.object(peers.axiom_models, "resolve_model_path",
            return_value=(peers.QWEN, "snapshot", self.spec)))
        stack.enter_context(patch.object(peers.axiom_models, "pinned_snapshot",
                                         return_value=("pinned", "whole-snapshot")))
        self.check = stack.enter_context(patch.object(peers.axiom_models, "check_snapshot"))

    def test_plain_bases_share_scoring_and_generation_prompt(self):
        for key in peers.nano29_peers.REPOS:
            forward, prompt, choice, generate, info = peers.load(key, self.mx, 2)
            self.base.assert_called_with(key, self.mx)
            self.assertEqual(prompt("Text\nAnswer:"), [3, 4])
            self.plain.encode.assert_called_with("Text\nAnswer:", add_special_tokens=False)
            self.assertEqual(choice("word"), [3, 4])
            self.plain.encode.assert_called_with(" word", add_special_tokens=False)
            batch = ((3, 4), (5, 6))
            self.assertIs(forward(batch), self.model.return_value)
            self.model.assert_called_with(batch, cache=None)
            self.steps.return_value = [(8, None), (9, None), (10, None)]
            self.assertEqual(generate("Text\nAnswer:"), " raw\n")
            self.plain.encode.assert_called_with("Text\nAnswer:", add_special_tokens=False)
            self.steps.assert_called_with((3, 4), self.model, max_tokens=2, prefill_step_size=128)
            self.plain.decode.assert_called_with([8, 9], skip_special_tokens=False)
            self.steps.return_value = [(0, None), (8, None)]
            generate("Text\nAnswer:")
            self.plain.decode.assert_called_with([], skip_special_tokens=False)
            self.assertEqual((info["weights"], info["max_tokens"], info["choice_prefix"]), ("sha", 2, " "))
            json.dumps(info)
        self.resolve.assert_not_called()

    def test_qwen_snapshot_template_and_stop_tokens(self):
        _, prompt, choice, generate, info = peers.load(peers.QWEN, self.mx)
        self.resolve.assert_called_once_with(peers.QWEN, capability="chat")
        self.check.assert_has_calls([call("snapshot", self.spec)] * 2)
        self.loader.assert_called_once_with("snapshot", lazy=False, trust_remote_code=False,
            tokenizer_config={"trust_remote_code": False, "local_files_only": True})
        self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
        self.assertEqual(prompt("Text"), [1, 8, 2])
        self.chat.apply_chat_template.assert_called_once_with([{"role": "user", "content": "Text"}],
            tokenize=True, return_dict=False, sanitize_control_tokens=True,
            add_generation_prompt=True, enable_thinking=False)
        self.assertEqual(choice("word"), [7, 8])
        self.chat.encode.assert_called_once_with("word", add_special_tokens=False)
        for stop in self.chat.eos_token_ids:
            self.steps.return_value = [(5, None), (stop, None), (6, None)]
            self.assertEqual(generate("Text"), "raw")
            self.steps.assert_called_with((1, 8, 2), self.model, max_tokens=32, prefill_step_size=128)
            self.chat.decode.assert_called_with([5], skip_special_tokens=False)
        self.assertEqual((info["snapshot_sha256"], info["choice_prefix"]), ("whole-snapshot", ""))
        self.assertFalse(info["enable_thinking"])
        json.dumps(info)

    def test_unknown_peers_and_invalid_caps_never_load(self):
        for key, cap in [("unlisted", 32), (peers.QWEN, 33), (peers.QWEN, True), (peers.QWEN, 0)]:
            with self.assertRaises(ValueError):
                peers.load(key, self.mx, cap)
        self.base.assert_not_called()
        self.resolve.assert_not_called()

    def test_refuse_drift_or_unsafe_renderer(self):
        for change in [dict(pinned_eval=False), dict(revision="changed"), dict(max_context=2047)]:
            with patch.dict(self.spec, change), self.assertRaisesRegex(ValueError, "pinned"):
                peers.load(peers.QWEN, self.mx)
        self.loader.assert_not_called()
        self.check.side_effect = [None, ValueError("snapshot changed")]
        with self.assertRaisesRegex(ValueError, "snapshot changed"):
            peers.load(peers.QWEN, self.mx)
        self.check.side_effect = None
        self.chat._chat_template = object()
        with self.assertRaisesRegex(ValueError, "template"):
            peers.load(peers.QWEN, self.mx)

    def test_context_boundary_invalid_choices_and_short_stream(self):
        _, prompt, choice, generate, _ = peers.load(peers.nano29_peers.PYTHIA, self.mx)
        self.steps.return_value = [(7, None)]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            generate("Text")
        self.plain.encode.return_value.ids = [8] * 2016
        self.assertEqual(len(prompt("Text")), 2016)
        for ids in [[], [8] * 2017]:
            self.plain.encode.return_value.ids = ids
            with self.assertRaisesRegex(ValueError, "context"):
                prompt("Text")
        self.plain.encode.return_value.ids = [7, 0]
        with self.assertRaisesRegex(ValueError, "stop tokens"):
            choice("word")
        for value in ["", " two", "two words"]:
            with self.assertRaisesRegex(ValueError, "one answer word"):
                choice(value)


if __name__ == "__main__":
    unittest.main()
