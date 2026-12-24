"""Exercise the transformer LoRA boundary without importing a GPU runtime."""

from contextlib import nullcontext
import json
from math import isfinite
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import axiom_mflux_lora as lora


class Half(float):
    """Simulate the adapter's FP16 multiply without requiring MLX."""

    def __mul__(self, value):
        try:
            return struct.unpack("e", struct.pack("e", float(self) * value))[0]
        except OverflowError:
            return float("inf")


class MFluxLoRATests(unittest.TestCase):
    def setUp(self):
        self.path = Path("style.safetensors")
        self.mapping = SimpleNamespace(model_path="blocks.{block}.q",
                                       possible_down_patterns=["t.{block}.lora_A.weight"],
                                       possible_up_patterns=["t.{block}.lora_B.weight"],
                                       possible_alpha_patterns=["t.{block}.alpha"],
                                       up_transform=None, down_transform=None)
        self.shapes = {"t.0.lora_A.weight": [2, 64], "t.0.lora_B.weight": [32, 2], "t.0.alpha": []}
        self.source = Mock()
        self.source.metadata.return_value = {}
        self.source.keys.side_effect = self.shapes.keys
        self.source.get_slice.side_effect = lambda n: SimpleNamespace(
            get_dtype=lambda: "F16", get_shape=lambda: self.shapes[n])
        self.data = {"t.0.lora_A.weight": Half(1), "t.0.lora_B.weight": Half(3), "t.0.alpha": 4}
        self.source.get_tensor.side_effect = lambda n: SimpleNamespace(T=self.data[n], item=lambda: self.data[n])
        self.open = Mock(return_value=nullcontext(self.source))
        self.loader, self.mx = Mock(), Mock()
        self.mx.isfinite.side_effect = lambda n: [isfinite(n)]
        self.mx.stack.side_effect = lambda values: [v.item() for v in values]
        self.mx.all.side_effect = lambda values: SimpleNamespace(item=lambda: all(values))
        self.loader._get_target_module.return_value = SimpleNamespace(weight=SimpleNamespace(shape=(32, 8)), bits=4)
        self.apply = self.loader._apply_lora_matrices_to_target
        self.enterContext(patch.dict(sys.modules, {
            "mlx": SimpleNamespace(core=self.mx, nn=SimpleNamespace(Linear=Mock, QuantizedLinear=SimpleNamespace)),
            "mlx.core": self.mx, "mlx.nn": Mock(),
            "safetensors": SimpleNamespace(safe_open=self.open),
            "mflux.models.common.lora.mapping.lora_loader": SimpleNamespace(LoRALoader=self.loader),
            "mflux.models.flux2.weights.flux2_lora_mapping": SimpleNamespace(
                Flux2LoRAMapping=SimpleNamespace(get_mapping=lambda: [self.mapping])),
        }))

    def test_direct_pair_and_scale_reach_only_the_mapped_projection(self):
        transformer = object()
        lora.apply_lora(transformer, "flux2-klein-4b", self.path, 0.65)
        self.open.assert_called_once_with(str(self.path), framework="mlx")
        self.apply.assert_called_once_with(
            transformer, "blocks.0.q",
            {"lora_A": 1, "lora_B": 6},
            0.65, role=None)

    def test_no_alpha_and_constant_metadata_alpha(self):
        self.shapes.pop("t.0.alpha")
        for metadata, expected in [
            ({}, 3),
            ({"alpha": "6", "rank": "2"}, 9),
            ({"lora_adapter_metadata": '{"lora_alpha": 4, "r": 2}'}, 6),
            ({"lora_adapter_metadata": '{"transformer.lora_alpha": 1, "transformer.use_dora": false}'}, 1.5),
        ]:
            with self.subTest(metadata=metadata):
                self.source.metadata.return_value = metadata
                lora.apply_lora(object(), "flux2-klein-4b", self.path, 1.0)
                self.assertEqual(self.apply.call_args.args[2], {"lora_A": 1, "lora_B": expected})

    def test_finite_half_overflow_after_folding_is_rejected_before_application(self):
        self.data["t.0.lora_B.weight"] = Half(40000)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            lora.apply_lora(object(), "flux2-klein-4b", self.path, 1.0)
        self.apply.assert_not_called()

    def test_reject_partial_files_alias_collisions_and_incompatible_projections(self):
        for extra in ({"t.1.lora_A.weight": [2, 64]}, {"t.0.lora_A": [2, 64]}, {"other": [1]},
                      {"t.0.lora_A.weight": [2, 8]}, {"t.0.lora_B.weight": [32, 1]},
                      {"t.0.lora_A.weight": [512, 64], "t.0.lora_B.weight": [32, 512]}):
            with self.subTest(extra=extra), patch.dict(self.shapes, extra), self.assertRaises(ValueError):
                lora.apply_lora(object(), "flux2-klein-4b", self.path, 1.0)
        self.apply.assert_not_called()

    def test_no_dynamic_metadata_patterns_or_unsupported_peft_flags(self):
        self.shapes.pop("t.0.alpha")
        for unsupported in ({"alpha_pattern": {"input": 1}}, {"use_dora": True}, {"use_rslora": True},
                            {"lora_bias": True}, {"bias": "all"}, {"peft_type": "ADALORA"},
                            {"lora_alpha": True}, {"unet.use_dora": True}):
            self.source.metadata.return_value = {
                "lora_adapter_metadata": json.dumps({"lora_alpha": 2, **unsupported})}
            with self.subTest(unsupported=unsupported), self.assertRaises(ValueError):
                lora.apply_lora(object(), "flux2-klein-4b", self.path, 1.0)
        self.apply.assert_not_called()

    def test_reject_conflicting_metadata_before_applying(self):
        for metadata in ({"alpha": "4", "rank": "3"}, {"alpha": "2", "rank": "2"}):
            with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                self.source.metadata.return_value = metadata
                lora.apply_lora(object(), "flux2-klein-4b", self.path, 1.0)
        self.apply.assert_not_called()

    def test_nonfinite_inputs(self):
        self.data["t.0.lora_A.weight"] = Half("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            lora.apply_lora(object(), "flux2-klein-4b", self.path, 1.0)
        self.apply.assert_not_called()

    def test_bad_inputs_stop_before_deserialization(self):
        for scale in (0, float("nan"), 2.01):
            with self.assertRaisesRegex(ValueError, "scale"):
                lora.apply_lora(object(), "flux2-klein-4b", self.path, scale)
        self.open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
