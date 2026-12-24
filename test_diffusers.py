"""Offline component selection and error handling without the optional image runtime."""

import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import axiom_diffusers as runtime


class DiffusersTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.index = {
            "_class_name": "StableDiffusionPipeline",
            "scheduler": ["diffusers", "DDIMScheduler"],
            "tokenizer": ["transformers", "CLIPTokenizer"],
            "text_encoder": ["transformers", "CLIPTextModel"],
            "unet": ["diffusers", "UNet2DConditionModel"],
            "vae": ["diffusers", "AutoencoderKL"],
            "feature_extractor": [None, None],
            "safety_checker": [None, None],
        }
        self.torch = Mock()
        self.torch.backends.mps.is_available.return_value = True
        self.torch.inference_mode.side_effect = contextlib.nullcontext
        self.pipe = Mock(safety_checker=None)
        self.pipe.return_value = SimpleNamespace(images=[object()], nsfw_content_detected=None)
        self.diffusers = Mock()
        self.diffusers.StableDiffusionPipeline.return_value = self.pipe
        self.diffusers.StableDiffusionXLPipeline.return_value = self.pipe
        self.transformers = Mock()
        self.checker = Mock()
        for cls in (self.transformers.CLIPTextModel, self.transformers.CLIPTextModelWithProjection,
                    self.diffusers.AutoencoderKL, self.diffusers.UNet2DConditionModel, self.checker):
            cls.from_pretrained.return_value = (Mock(), {})
        self.enterContext(patch.dict(sys.modules, {
            "torch": self.torch, "diffusers": self.diffusers, "transformers": self.transformers,
            "diffusers.pipelines.stable_diffusion.safety_checker":
                SimpleNamespace(StableDiffusionSafetyChecker=self.checker),
        }))
        self.enterContext(patch.dict(os.environ, PYTORCH_MPS_HIGH_WATERMARK_RATIO="1.7"))
        for part in ("unet", "text_encoder", "vae", "safety_checker", "text_encoder_2"):
            (self.folder / part).mkdir()

    def generate(self, family="sd"):
        (self.folder / "model_index.json").write_text(json.dumps(self.index))
        return runtime.generate(self.folder, family, "lake", seed=0, width=512, height=384,
                                steps=4, guidance=0.0)

    def test_sd_single_and_sharded_fp16_variants_are_component_local(self):
        (self.folder / "unet/diffusion_pytorch_model.fp16.safetensors").touch()
        (self.folder / "text_encoder/model.safetensors.index.fp16.json").touch()
        (self.folder / "vae/diffusion_pytorch_model.safetensors.index.json").touch()
        (self.folder / "vae/shard.fp16.safetensors").touch()
        self.assertIs(self.generate(), self.pipe.return_value.images[0])
        for name, cls, variant in [
                ("unet", self.diffusers.UNet2DConditionModel, "fp16"),
                ("text_encoder", self.transformers.CLIPTextModel, "fp16"),
                ("vae", self.diffusers.AutoencoderKL, None)]:
            cls.from_pretrained.assert_called_once_with(
                str(self.folder / name), dtype=self.torch.float16, use_safetensors=True,
                variant=variant, local_files_only=True, low_cpu_mem_usage=True, output_loading_info=True,
            )
        self.diffusers.DDIMScheduler.from_pretrained.assert_called_once_with(
            str(self.folder / "scheduler"), local_files_only=True)
        self.transformers.CLIPTokenizer.from_pretrained.assert_called_once_with(
            str(self.folder / "tokenizer"), local_files_only=True)
        self.diffusers.StableDiffusionPipeline.from_pretrained.assert_not_called()
        self.assertIsNone(self.diffusers.StableDiffusionPipeline.call_args.kwargs["safety_checker"])
        self.torch.mps.set_per_process_memory_fraction.assert_called_once_with(1.0)
        self.torch.Generator.assert_called_once_with(device="cpu")
        self.torch.Generator.return_value.manual_seed.assert_called_once_with(0)
        self.pipe.enable_attention_slicing.assert_called_once_with()
        self.pipe.vae.enable_tiling.assert_called_once_with()
        self.pipe.to.assert_called_once_with("mps")
        self.pipe.assert_called_once_with(
            prompt="lake", width=512, height=384, num_inference_steps=4, guidance_scale=0.0,
            generator=self.torch.Generator.return_value.manual_seed.return_value,
        )

    def test_xl_uses_second_clip_encoder_and_preserves_stricter_memory_limit(self):
        del self.index["safety_checker"]
        self.index.update(_class_name="StableDiffusionXLPipeline", tokenizer_2=["transformers", "CLIPTokenizer"],
                          text_encoder_2=["transformers", "CLIPTextModelWithProjection"],
                          force_zeros_for_empty_prompt=False, add_watermarker=False)
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.65"
        self.generate("sdxl")
        self.diffusers.StableDiffusionPipeline.assert_not_called()
        components = self.diffusers.StableDiffusionXLPipeline.call_args.kwargs
        self.assertFalse(components["force_zeros_for_empty_prompt"])
        self.assertFalse(components["add_watermarker"])
        self.assertIs(components["text_encoder_2"],
                      self.transformers.CLIPTextModelWithProjection.from_pretrained.return_value[0])
        self.transformers.CLIPTokenizer.from_pretrained.assert_called_with(
            str(self.folder / "tokenizer_2"), local_files_only=True)
        self.torch.mps.set_per_process_memory_fraction.assert_called_once_with(0.65)

    def test_declared_safety_checker_is_required_and_its_decision_is_respected(self):
        self.index.update(safety_checker=["stable_diffusion", "StableDiffusionSafetyChecker"],
                          feature_extractor=["transformers", "CLIPImageProcessor"])
        self.pipe.safety_checker = self.checker.from_pretrained.return_value[0]
        self.pipe.return_value.nsfw_content_detected = [False]
        self.generate()
        config = self.diffusers.StableDiffusionPipeline.call_args.kwargs
        self.assertIs(config["safety_checker"], self.pipe.safety_checker)
        self.assertTrue(self.checker.from_pretrained.call_args.kwargs["use_safetensors"])
        self.transformers.CLIPImageProcessorPil.from_pretrained.assert_called_once_with(
            str(self.folder / "feature_extractor"), local_files_only=True)
        for flags in ([True], None, [], [None], [False, False]):
            self.pipe.return_value.nsfw_content_detected = flags
            with self.assertRaisesRegex(RuntimeError, "safety checker"):
                self.generate()

    def test_incomplete_weights_stop_before_inference(self):
        self.index.update(safety_checker=["stable_diffusion", "StableDiffusionSafetyChecker"],
                          feature_extractor=["transformers", "CLIPImageProcessor"])
        for field in ("missing_keys", "mismatched_keys", "error_msgs"):
            self.checker.from_pretrained.return_value = (Mock(), {field: ["concept_embeds"]})
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "safety_checker weights"):
                self.generate()
        self.pipe.assert_not_called()

    def test_incompatible_family_and_custom_scheduler_rejected_before_loading(self):
        with self.assertRaises(ValueError):
            self.generate("sdxl")
        self.index["scheduler"] = ["diffusers", "CustomScheduler"]
        with self.assertRaises(ValueError):
            self.generate()
        self.diffusers.UNet2DConditionModel.from_pretrained.assert_not_called()
        self.diffusers.CustomScheduler.from_pretrained.assert_not_called()

    def test_no_mps_or_missing_image_reports_an_error(self):
        self.torch.backends.mps.is_available.return_value = False
        with self.assertRaisesRegex(RuntimeError, "MPS"):
            self.generate()
        self.pipe.assert_not_called()
        self.torch.backends.mps.is_available.return_value = True
        self.pipe.return_value.images = []
        with self.assertRaisesRegex(RuntimeError, "single image"):
            self.generate()
