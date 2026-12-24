"""Offline end-to-end image installs through a simulated public Hugging Face client."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import axiom_hub as hub
import axiom_model_manager as manager
import axiom_models as models
import axiom_resources


REPO = "artist/Custom-Model"
REVISION = "e" * 40
UNET = "unet/diffusion_pytorch_model.fp16.safetensors"


def encoded(**fields):
    return json.dumps(fields).encode()


def tensor():
    header = encoded(weight=dict(dtype="F16", shape=[1], data_offsets=[0, 2]))
    header += b" " * (-len(header) % 8)
    return struct.pack("<Q", len(header)) + header + b"\x00\x00"


def image_files():
    return {
        "model_index.json": encoded(
            _class_name="StableDiffusionPipeline", scheduler=["diffusers", "DDIMScheduler"],
            text_encoder=["transformers", "CLIPTextModel"], tokenizer=["transformers", "CLIPTokenizer"],
            unet=["diffusers", "UNet2DConditionModel"], vae=["diffusers", "AutoencoderKL"],
            safety_checker=[None, None], feature_extractor=[None, None], requires_safety_checker=False),
        "scheduler/scheduler_config.json": encoded(_class_name="DDIMScheduler"),
        "text_encoder/config.json": encoded(model_type="clip_text_model", architectures=["CLIPTextModel"]),
        "text_encoder/model.safetensors": tensor(),
        "tokenizer/merges.txt": b"#version: 0.2\n",
        "tokenizer/vocab.json": b'{"a":0}',
        "tokenizer/tokenizer_config.json": encoded(tokenizer_class="CLIPTokenizer"),
        "tokenizer/special_tokens_map.json": b"{}",
        "unet/config.json": encoded(_class_name="UNet2DConditionModel", in_channels=4, out_channels=4),
        UNET: tensor(),
        "vae/config.json": encoded(_class_name="AutoencoderKL", in_channels=3, latent_channels=4),
        "vae/diffusion_pytorch_model.safetensors": tensor(),
    }


class ImageLibraryTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        stack.enter_context(patch.multiple(models, LOCAL=root, MODELS_DIR=root / "qwen-models",
                                           LIBRARY=root / "models", DEFAULTS=root / "defaults.json"))
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(patch.object(axiom_resources, "unified_memory_gb", return_value=16))
        self.files = image_files()
        self.sizes = {}
        self.fetched = []
        sdk = stack.enter_context(patch.object(hub, "_hub")).return_value
        self.metadata = sdk.HfApi.return_value.model_info
        self.metadata.side_effect = self.describe
        self.transfer = sdk.hf_hub_download
        self.transfer.side_effect = self.fetch

    def describe(self, repo, **kwargs):
        siblings = []
        for name, data in self.files.items():
            size = self.sizes.get(name, len(data))
            lfs = SimpleNamespace(size=size, sha256=hashlib.sha256(data).hexdigest())
            siblings.append(SimpleNamespace(rfilename=name, size=size, lfs=lfs, blob_id=None))
        return SimpleNamespace(id=repo, sha=REVISION, private=False, gated=False, siblings=siblings)

    def fetch(self, *, filename, local_dir, **kwargs):
        self.fetched.append(filename)
        output = Path(local_dir) / filename
        output.parent.mkdir(exist_ok=True)
        output.write_bytes(self.files[filename])
        return output

    def install(self, **kwargs):
        return manager.install(REPO, kind="image", alias="studio", **kwargs)

    def assert_no_weights(self):
        self.assertFalse([name for name in self.fetched if name.endswith(".safetensors")])
        self.assertFalse((models.LIBRARY / "studio").exists())
        self.assertFalse(models.DEFAULTS.exists())

    def test_preview_and_mixed_variants_select_one_weight_set_per_component(self):
        expected = set(self.files)
        self.files.update({"unet/diffusion_pytorch_model.safetensors": tensor(),
                           "unet/diffusion_pytorch_model.bin": b"pickle", "model.safetensors": tensor(),
                           "pipeline.py": b"pass", "unet/../unsafe.json": b"{}"})
        self.install(dry_run=True)
        self.assertIn("model_index.json", self.fetched)
        self.assert_no_weights()
        self.assertEqual(self.install(), "studio")
        self.assertEqual(set(self.fetched), expected)
        self.assertTrue(all(call.kwargs["revision"] == REVISION for call in self.transfer.call_args_list))
        self.assertFalse(models.DEFAULTS.exists())
        self.metadata.reset_mock()
        self.assertEqual(manager.install(REPO, kind="image"), "studio")
        self.assertEqual(models.set_default("image", REPO), "studio")
        key, path, spec = models.resolve_model_path(capability="image")
        self.assertEqual((key, spec["backend"], spec["family"]), ("studio", "diffusers", "sd"))
        self.assertEqual({p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}, expected)
        row = next(row for row in models.list_models() if row["key"] == key)
        self.assertTrue(row["installed"])
        self.assertEqual(row["defaults"], ["image"])
        for other in ("chat", "code", "agent", "vision"):
            with self.assertRaises(ValueError):
                models.set_default(other, key)
        self.assertEqual(models.set_default("image", None), "flux2-klein-4b-q4")
        self.metadata.assert_not_called()

    def test_xl_requires_both_encoders_and_tokenizers(self):
        index = json.loads(self.files["model_index.json"])
        index.update(_class_name="StableDiffusionXLPipeline", tokenizer_2=index["tokenizer"], add_watermarker=None,
                     text_encoder_2=["transformers", "CLIPTextModelWithProjection"])
        self.files["model_index.json"] = encoded(**index)
        with self.assertRaises(ValueError):
            self.install()
        self.assert_no_weights()
        self.files.update({name.replace("tokenizer/", "tokenizer_2/"): data
                           for name, data in self.files.items() if name.startswith("tokenizer/")})
        self.files["text_encoder_2/config.json"] = encoded(
            model_type="clip_text_model", architectures=["CLIPTextModelWithProjection"])
        self.files["text_encoder_2/model.safetensors"] = tensor()
        self.install()
        self.assertEqual(models.resolve_model_path("studio", capability="image")[2]["family"], "sdxl")

    def test_unsupported_pipeline_and_untrusted_components_fail_before_weights(self):
        for name, changes in (
            ("model_index.json", {"_class_name": "StableDiffusionInpaintPipeline"}),
            ("model_index.json", {"unet": ["custom.pipeline", "UNet2DConditionModel"]}),
            ("model_index.json", {"scheduler": ["diffusers", "UnknownScheduler"]}),
            ("model_index.json", {"requires_safety_checker": True}),
            ("unet/config.json", {"in_channels": 9}),
            ("unet/config.json", {"transformer_layers_per_block": [1, 2, [10, 100000]]}),
            ("unet/config.json", {"reverse_transformer_layers_per_block": 100000}),
            ("text_encoder/config.json", {"intermediate_size": 2**30}),
            ("text_encoder/config.json", {"auto_map": {"AutoModel": "custom.Class"}}),
            ("tokenizer/tokenizer_config.json", {"auto_map": {"AutoTokenizer": "custom.Class"}}),
        ):
            data = {**json.loads(self.files[name]), **changes}
            with self.subTest(name=name, changes=changes), patch.dict(self.files, {name: encoded(**data)}):
                with self.assertRaises(ValueError):
                    self.install()
                self.assert_no_weights()

    def test_normal_xl_layer_counts_and_bounded_tokenizer_assets(self):
        config = json.loads(self.files["unet/config.json"])
        self.files["unet/config.json"] = encoded(**config, transformer_layers_per_block=[1, 2, 10])
        self.install(dry_run=True)
        self.sizes["tokenizer/vocab.json"] = 50 * 1024**2
        with self.assertRaisesRegex(ValueError, "tokenizer assets"):
            self.install()
        self.assert_no_weights()

    def test_declared_safety_checker_is_required_and_preserved(self):
        index = json.loads(self.files["model_index.json"])
        index.update(safety_checker=["stable_diffusion", "StableDiffusionSafetyChecker"],
                     feature_extractor=["transformers", "CLIPImageProcessor"], requires_safety_checker=True)
        self.files["model_index.json"] = encoded(**index)
        with self.assertRaises(ValueError):
            self.install()
        self.assert_no_weights()
        self.files.update({
            "safety_checker/config.json": encoded(architectures=["StableDiffusionSafetyChecker"], model_type="clip"),
            "safety_checker/model.safetensors": tensor(),
            "feature_extractor/preprocessor_config.json": encoded(image_processor_type="CLIPImageProcessor"),
        })
        self.install()
        self.assertIn("safety_checker/model.safetensors", self.fetched)
        self.assertIn("feature_extractor/preprocessor_config.json", self.fetched)

    def test_missing_and_out_of_component_shards_are_rejected(self):
        self.files.pop(UNET)
        stem = "unet/diffusion_pytorch_model"
        self.files[stem + "-00001-of-00001.safetensors"] = tensor()
        for target in ("../text_encoder/model.safetensors", "missing.safetensors"):
            self.files[stem + ".safetensors.index.json"] = encoded(weight_map={"weight": target})
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.install()
            self.assert_no_weights()

        shard = "diffusion_pytorch_model-00001-of-00001.safetensors"
        index = stem + ".safetensors.index.json"
        for entries in ({}, {"metadata": 10}):
            self.files[index] = encoded(weight_map={"weight": shard}, **entries)
            with self.assertRaisesRegex(ValueError, "shards"):
                self.install()
            self.assert_no_weights()
        self.files[index] = encoded(weight_map={"another_weight": shard}, metadata={})
        with self.assertRaisesRegex(ValueError, "Tensor names"):
            self.install()
        self.assertFalse((models.LIBRARY / "studio").exists())
        self.files[index] = encoded(weight_map={"weight": shard}, metadata={})
        self.install()
        self.assertIn("unet/" + shard, self.fetched)

    def test_16_gib_memory_budget_blocks_oversize_model_even_with_free_disk(self):
        self.sizes[UNET] = 10 * 1024**3
        with patch.object(manager.shutil, "disk_usage", return_value=SimpleNamespace(free=30 * 1024**3)):
            with self.assertRaisesRegex(ValueError, "budget"):
                self.install()
        self.assert_no_weights()

    def test_disk_and_metadata_bounds_apply_before_weight_download(self):
        with patch.object(manager.shutil, "disk_usage", return_value=SimpleNamespace(free=1)), \
             redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()) as out:
            self.install(dry_run=True)
            self.assertIn("12 GiB budget", out.getvalue())
            self.assertIn("Insufficient disk space", err.getvalue())
            with self.assertRaises(ValueError):
                self.install()
        self.assert_no_weights()
        self.fetched.clear()
        self.sizes["model_index.json"] = 16 * 1024**2
        with self.assertRaises(ValueError):
            self.install()
        self.assertNotIn("model_index.json", self.fetched)
        self.assert_no_weights()

    def test_transfer_interruption_and_corrupt_header_never_publish(self):
        def interrupted(**kwargs):
            path = self.fetch(**kwargs)
            if kwargs["filename"] == UNET:
                raise KeyboardInterrupt
            return path

        self.transfer.side_effect = interrupted
        with self.assertRaises(KeyboardInterrupt):
            self.install()
        self.assertEqual(list(models.LIBRARY.iterdir()), [])
        self.transfer.side_effect = self.fetch
        self.files[UNET] = b"not a safetensors file"
        with self.assertRaises(ValueError):
            self.install()
        self.assertEqual(list(models.LIBRARY.iterdir()), [])
        self.assertFalse(models.DEFAULTS.exists())

    def test_resolving_a_saved_default_rechecks_manifest_and_files(self):
        self.install()
        models.set_default("image", "studio")
        root = models.LIBRARY / "studio"
        path = root / "install.json"
        record = json.loads(path.read_bytes())
        for change in ({"family": "sdxl"}, {"backend": "custom"}):
            revised = {**record, "image": {**record["image"], **change}}
            path.write_bytes(encoded(**revised))
            with self.subTest(change=change), self.assertRaises(ValueError):
                models.resolve_model_path(capability="image")
        path.write_bytes(encoded(**record))
        weight = root / "snapshot" / UNET
        weight.write_bytes(b"X" * weight.stat().st_size)
        with self.assertRaisesRegex(ValueError, "Checksum"):
            models.resolve_model_path(capability="image")
