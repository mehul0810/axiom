"""Offline single-file checkpoint regressions, without the optional image runtime."""

from contextlib import ExitStack, nullcontext, redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import axiom_checkpoint as checkpoint
import axiom_import
import axiom_models as models
import axiom_resources
from test_image_library import image_files, tensor
from test_model_import import write_files


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        local = root / "local"
        stack.enter_context(patch.multiple(models, LOCAL=local, MODELS_DIR=local / "qwen-models",
                                           LIBRARY=local / "models", DEFAULTS=local / "defaults.json"))
        stack.enter_context(patch.object(axiom_resources, "unified_memory_gb", return_value=16))
        self.session = stack.enter_context(patch.object(axiom_resources, "model_session"))
        stack.enter_context(redirect_stdout(io.StringIO()))
        self.source = root / "custom.safetensors"
        self.source.write_bytes(tensor())
        write_files(root / "export", image_files())
        axiom_import.import_model(root / "export", alias="base")
        self.base = models.LIBRARY / "base" / "snapshot"

    def test_preview_uses_isolated_offline_worker_without_installing(self):
        with patch.dict(os.environ, AXIOM_IMAGE_PYTHON=sys.executable), \
                patch.object(checkpoint.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run:
            checkpoint.import_checkpoint(self.source, base="base", alias="custom", dry_run=True)
        run.assert_called_once()
        command, = run.call_args.args
        self.assertEqual(command[:3], [sys.executable, "-I", "-B"])
        options = run.call_args.kwargs
        for flag in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_IMPLICIT_TOKEN",
                     "HF_HUB_DISABLE_TELEMETRY"):
            self.assertEqual(options["env"][flag], "1")
        request = json.loads(options["input"])
        self.assertIsNone(request["output"])
        self.assertEqual(request["base"], str(self.base))
        self.assertEqual(set(request["files"]), set(image_files()))
        self.session.assert_not_called()
        self.assertFalse((models.LIBRARY / "custom").exists())

    def test_failed_conversion_removes_partial_output_and_preserves_inputs(self):
        def fail(request):
            work = Path(request["output"])
            (work / "partial.safetensors").write_bytes(b"partial")
            raise ValueError("Shape mismatch")

        with patch.object(checkpoint, "_worker", side_effect=fail) as worker, \
                self.assertRaisesRegex(ValueError, "Shape mismatch"):
            checkpoint.import_checkpoint(self.source, base="base", alias="custom")
        self.assertFalse(Path(worker.call_args.args[0]["output"]).exists())
        self.assertEqual(self.source.read_bytes(), tensor())
        self.assertFalse((models.LIBRARY / "custom").exists())
        for name, content in image_files().items():
            self.assertEqual((self.base / name).read_bytes(), content)


class ConversionTests(unittest.TestCase):
    def test_ldm_rejects_cropped_vae_kernels_and_overlapping_openclip_projections(self):
        def weight(*shape):
            return SimpleNamespace(ndim=len(shape), shape=shape, numel=lambda: math.prod(shape))

        vae = "first_stage_model.encoder.mid.attn_1.q.weight"
        attn = "conditioner.embedders.1.model.transformer.resblocks.0.attn."
        weights = {vae: weight(2, 2, 1, 1), attn + "in_proj_weight": weight(6, 2)}
        # Model Diffusers squeezing the VAE projection and splitting fused Q/K/V.
        convert = Mock()
        convert.convert_ldm_unet_checkpoint.return_value = {}
        convert.convert_ldm_clip_checkpoint.return_value = {}
        convert.convert_ldm_vae_checkpoint.return_value = {"q": weight(2, 2)}
        convert.convert_open_clip_checkpoint.return_value = {key: weight(2, 2) for key in "qkv"}
        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict(sys.modules, {"diffusers.loaders": SimpleNamespace(single_file_utils=convert)}):
            folder = Path(tmp)
            write_files(folder, {"vae/config.json": b"{}", "unet/config.json": b"{}",
                                 "text_encoder_2/config.json": b'{"hidden_size":2}'})
            checkpoint._convert(weights, folder, "sdxl")
            with self.assertRaisesRegex(ValueError, "1x1"):
                checkpoint._convert({**weights, vae: weight(2, 2, 3, 3)}, folder, "sdxl")
            with self.assertRaisesRegex(ValueError, "overlapping"):
                checkpoint._convert({**weights, attn + "q_proj.weight": weight(2, 2)}, folder, "sdxl")
            with self.assertRaisesRegex(ValueError, "unsupported"):
                checkpoint._convert({**weights, attn + "in_proj_weight": weight(7, 2)}, folder, "sdxl")

    def test_preview_rejects_clip_names_that_collide_after_removing_the_wrapper(self):
        token = "embeddings.token_embedding.weight"
        names = {"unet": "weight", "vae": "weight", "text_encoder": token}
        source = ["unet.weight", "vae.weight", "text_encoder.text_model." + token]

        def open_header(path, *, framework, device):
            keys = source if path == "input" else [names[Path(path).parent.name]]
            view = SimpleNamespace(get_shape=lambda: [1], get_dtype=lambda: "F16")
            return nullcontext(SimpleNamespace(keys=lambda: keys, get_slice=lambda key: view))

        def empty(shape, *, device):
            self.assertEqual(device, "meta")
            return SimpleNamespace(shape=shape)

        request = dict(source="input", base="base", family="sd",
                       files=[part + "/model.safetensors" for part in names])
        modules = {"torch": SimpleNamespace(empty=empty), "safetensors": SimpleNamespace(safe_open=open_header),
                   "safetensors.torch": SimpleNamespace(save_file=self.fail)}
        with patch.dict(sys.modules, modules):
            checkpoint._prepare(request)
            source.append("text_encoder." + token)
            with self.assertRaisesRegex(ValueError, "Overlapping CLIP"):
                checkpoint._prepare(request)


if __name__ == "__main__":
    unittest.main()
