"""Exercise the UNet adapter contract without importing the optional image stack."""

from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from axiom_sd_lora import apply_lora


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.path = Path("adapter.safetensors")
        self.name = "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q"
        self.base = "unet." + self.name
        self.a = self.base + ".lora_A.weight"
        self.b = self.base + ".lora_B.weight"
        self.weight = Mock(shape=(64, 32))
        self.unet = Mock()
        self.unet.named_parameters.return_value = [(self.name + ".weight", self.weight),
                                                   ("other.weight", Mock(shape=(64, 32)))]
        self.torch = Mock()
        self.torch.no_grad.return_value = nullcontext()
        self.torch.isfinite.return_value.all.return_value.item.return_value = True
        self.header = {self.a: [4, 32], self.b: [64, 4]}
        self.data = {self.a: Mock(), self.b: Mock()}
        self.dtype = "F16"
        self.reader = SimpleNamespace(
            metadata=Mock(return_value=None),
            keys=self.header.keys, get_tensor=self.data.__getitem__,
            get_slice=lambda k: SimpleNamespace(get_shape=lambda: self.header[k], get_dtype=lambda: self.dtype),
        )
        self.open = Mock(return_value=nullcontext(self.reader))
        self.enterContext(patch.dict(sys.modules, {
            "torch": self.torch, "safetensors": SimpleNamespace(safe_open=self.open),
        }))

    def test_cpu_delta_and_explicit_alpha(self):
        self.header[self.base + ".alpha"] = []
        self.data[self.base + ".alpha"] = Mock()
        self.data[self.base + ".alpha"].item.return_value = 2.0
        apply_lora(self.unet, self.path, 0.5)
        self.open.assert_called_once_with(str(self.path), framework="pt", device="cpu")
        self.torch.addmm.assert_called_once_with(self.weight.float.return_value,
                                                 self.data[self.b].float.return_value,
                                                 self.data[self.a].float.return_value, alpha=0.25)
        self.weight.copy_.assert_called_once_with(self.torch.addmm.return_value.to.return_value)

    def test_kohya_names_default_to_rank_for_alpha(self):
        prefix = "lora_unet_" + self.name.replace(".", "_")
        for original, side in ((self.a, "down"), (self.b, "up")):
            key = f"{prefix}.lora_{side}.weight"
            self.header[key] = self.header.pop(original)
            self.data[key] = self.data.pop(original)
        apply_lora(self.unet, self.path, 0.75)
        self.assertEqual(self.torch.addmm.call_args.kwargs["alpha"], 0.75)

    def test_diffusers_adapter_metadata_sets_constant_alpha(self):
        for prefix in ("unet.", ""):
            with self.subTest(prefix=prefix):
                config = {prefix + name: value for name, value in {
                    "lora_alpha": 2, "r": 4, "peft_type": "LORA", "use_rslora": False,
                    "target_modules": ["to_q"], "alpha_pattern": {}, "rank_pattern": {}, "use_dora": False,
                }.items()}
                self.reader.metadata.return_value = {"format": "pt", "lora_adapter_metadata": json.dumps(config)}
                apply_lora(self.unet, self.path, 1.0)
                self.assertEqual(self.torch.addmm.call_args.kwargs["alpha"], 0.5)

    def test_invalid_or_unsupported_metadata_never_merges(self):
        for changes in ({"unet.r": 8}, {"unet.r": None}, {"unet.use_dora": True}, {"unet.use_rslora": True},
                        {"unet.alpha_pattern": {"(a+)+": 2}}, {"unet.lora_bias": True},
                        {"unet.rank_pattern": {"to_q": 4}}, {"unet.lora_alpha": True},
                        {"unet.lora_alpha": float("nan")}, {"text_encoder.lora_alpha": 5}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.reader.metadata.return_value = {
                    "lora_adapter_metadata": json.dumps({"unet.lora_alpha": 2, **changes}),
                }
                apply_lora(self.unet, self.path, 1.0)
        for invalid in ("{", "null", "[]", "{}", '{"unet.lora_alpha": 2, "unet.lora_alpha": 4}'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.reader.metadata.return_value = {"lora_adapter_metadata": invalid}
                apply_lora(self.unet, self.path, 1.0)
        for metadata in ({"lora_adapter_metadata": '{"unet.lora_alpha": 2}', "alpha": "5", "rank": "4"},
                         {"alpha": "nan", "rank": "4"}, {"alpha": "1", "rank": "4.9"},
                         {"alpha": "1", "rank": "4", "use_dora": "true"}):
            with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                self.reader.metadata.return_value = metadata
                apply_lora(self.unet, self.path, 1.0)
        self.torch.addmm.assert_not_called()

    def test_conflicting_tensor_and_metadata_alpha_rejected_before_merging(self):
        self.reader.metadata.return_value = {"lora_adapter_metadata": '{"unet.lora_alpha": 2}'}
        self.header[self.base + ".alpha"] = []
        self.data[self.base + ".alpha"] = Mock()
        self.data[self.base + ".alpha"].item.return_value = 4.0
        with self.assertRaisesRegex(ValueError, "alpha"):
            apply_lora(self.unet, self.path, 1.0)
        self.torch.addmm.assert_not_called()

    def test_incomplete_unsupported_duplicate_and_misshapen_entries_are_rejected(self):
        for changes in ({self.a: []}, {self.a: [0, 32]}, {self.a: [4, 16]},
                        {self.b: [32, 4]}, {self.b: [64, 8]}, {self.b: [64, 4, 1, 1]},
                        {"unet.other.lora_A.weight": [4, 32]}, {self.base + ".lora.down.weight": [4, 32]},
                        {"text_encoder.foo.lora_B.weight": [64, 4]}, {self.base + ".alpha": [2]}):
            with self.subTest(changes=changes), patch.dict(self.header, changes), self.assertRaises(ValueError):
                apply_lora(self.unet, self.path, 1.0)
        self.dtype = "I32"
        with self.assertRaises(ValueError):
            apply_lora(self.unet, self.path, 1.0)
        self.dtype = "F16"
        self.header.pop(self.b)
        with self.assertRaises(ValueError):
            apply_lora(self.unet, self.path, 1.0)
        self.header.clear()
        with self.assertRaises(ValueError):
            apply_lora(self.unet, self.path, 1.0)
        self.weight.copy_.assert_not_called()

    def test_invalid_alpha_or_overflow_after_cast_never_reaches_inference(self):
        self.torch.isfinite.return_value.all.return_value.item.return_value = False
        with self.assertRaisesRegex(ValueError, "finite"):
            apply_lora(self.unet, self.path, 1.0)
        self.torch.isfinite.return_value.all.return_value.item.return_value = True
        self.header[self.base + ".alpha"] = [1]
        self.data[self.base + ".alpha"] = Mock()
        for alpha in (0.0, float("nan"), float("inf")):
            self.data[self.base + ".alpha"].item.return_value = alpha
            with self.assertRaisesRegex(ValueError, "alpha"):
                apply_lora(self.unet, self.path, 1.0)
        self.weight.copy_.assert_not_called()
