"""Offline tests for MFLUX snapshot admission and the local-only loader."""

import json
from math import prod
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import axiom_mflux as mflux


SHARD = "0.safetensors"
INDEX = "model.safetensors.index.json"


def layers(name, count, key):
    return {f"{name}.{i}.{key}.weight": [1] for i in range(count)}


def fixture(z_image=False):
    text = {"embed_tokens.weight": [1], "norm.weight": [2560],
            **layers("layers", 36, "self_attn.q_proj")}
    if z_image:
        transformer = {"all_x_embedder.2-1.weight": [3840, 8], "cap_embedder.1.weight": [3840, 320],
                       "x_pad_token": [1], **layers("layers", 30, "attention.to_q"),
                       **layers("noise_refiner", 2, "attention.to_q"),
                       **layers("context_refiner", 2, "attention.to_q")}
        vae = {"decoder.conv_in.conv.weight": [512, 3, 3, 16]}
    else:
        transformer = {"x_embedder.weight": [3072, 16], "context_embedder.weight": [3072, 960],
                       "double_stream_modulation_img.linear.weight": [1],
                       **layers("transformer_blocks", 5, "attn.to_q"),
                       **layers("single_transformer_blocks", 20, "attn.to_qkv_mlp_proj")}
        vae = {"bn.running_mean": [128], "bn.running_var": [128],
               "decoder.conv_in.weight": [512, 3, 3, 32]}
    return {"transformer": transformer, "text_encoder": text, "vae": vae}


def write_shard(path, shapes, bits="4"):
    header = {"__metadata__": {"mflux_version": "0.19.0", "quantization_level": bits}}
    offset = 0
    for name, shape in shapes.items():
        packed = len(shape) == 2
        end = offset + prod(shape) * (4 if packed else 2)
        header[name] = dict(dtype="U32" if packed else "BF16", shape=shape, data_offsets=[offset, end])
        offset = end
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with path.open("wb") as stream:
        stream.write(len(raw).to_bytes(8, "little") + raw)
        stream.truncate(stream.tell() + offset)  # Sparse placeholder, no model data.


class MfluxTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()
        self.prepare()

    def prepare(self, z_image=False):
        self.shapes = fixture(z_image)
        self.tokenizer = dict(tokenizer_class="Qwen2Tokenizer", chat_template="{{ messages }}")
        self.metadata = {"tokenizer/tokenizer_config.json": self.tokenizer}
        self.files = {"tokenizer/tokenizer.json"}
        for part, tensors in self.shapes.items():
            name = f"{part}/{INDEX}"
            self.metadata[name] = dict(metadata=dict(mflux_version="0.19.0", quantization_level=4),
                                       weight_map=dict.fromkeys(tensors, SHARD))
            self.files.add(f"{part}/{SHARD}")
        self.files.update(self.metadata)

    def read(self, path):
        return self.metadata[str(path.relative_to(self.folder))]

    def inspect(self):
        return mflux.inspect_export(self.folder, self.files, self.read)

    def verify(self):
        return mflux.verify_export(self.folder, self.files, self.read)

    def write_weights(self):
        for part, shapes in self.shapes.items():
            (self.folder / part).mkdir(exist_ok=True)
            write_shard(self.folder / part / SHARD, shapes)

    def test_inspection_precedes_download_and_verification_matches_for_both_layouts(self):
        for z_image, family, base in [(False, "flux2-klein-4b", "flux2-klein-base-4b"),
                                      (True, "z-image-turbo", "z-image")]:
            with self.subTest(family=family):
                self.prepare(z_image)
                self.tokenizer.pop("chat_template")
                self.files.add("tokenizer/chat_template.jinja")
                profile = dict(backend="mflux", bits=4, family=family)
                self.assertEqual(self.inspect(), profile)
                self.write_weights()
                self.assertEqual(self.verify(), profile)
                self.metadata["mflux_model.json"] = dict(model_name="owner/custom", base_model=base, quantize=4)
                self.files.add("mflux_model.json")
                self.assertEqual(self.verify(), {**profile, "family": base})

    def test_conflicting_manifest_or_missing_layer(self):
        self.files.add("mflux_model.json")
        self.metadata["mflux_model.json"] = dict(model_name="z-image-turbo", quantize=4)
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.inspect()
        self.files.remove("mflux_model.json")
        self.metadata[f"text_encoder/{INDEX}"]["weight_map"].pop("layers.35.self_attn.q_proj.weight")
        with self.assertRaisesRegex(ValueError, "text encoder"):
            self.inspect()

    def test_rejects_unsafe_or_incomplete_metadata_before_fetching_weights(self):
        for key in ("auto_map", "tokenizer_file", "vocab_file", "merges_file"):
            with self.subTest(key=key), patch.dict(self.tokenizer, {key: "/outside"}):
                with self.assertRaisesRegex(ValueError, "tokenizer"):
                    self.inspect()
        with self.assertRaisesRegex(ValueError, "shards"):
            mflux.inspect_export(self.folder, self.files - {f"vae/{SHARD}"}, self.read)
        index = self.metadata[f"vae/{INDEX}"]
        for key, value in (("extra", "../outside.safetensors"), ("layers.999999999.weight", SHARD)):
            with self.subTest(key=key), patch.dict(index["weight_map"], {key: value}):
                with self.assertRaisesRegex(ValueError, "Unsafe"):
                    self.inspect()
        index["metadata"]["quantization_level"] = 8
        with self.assertRaisesRegex(ValueError, "quantization"):
            self.inspect()

    def test_verification_reads_actual_header_and_payload_size(self):
        self.write_weights()
        file = self.folder / "vae" / SHARD
        vae = self.shapes["vae"]
        write_shard(file, vae, bits="8")
        with self.assertRaisesRegex(ValueError, "quantization"):
            self.verify()
        write_shard(file, {**vae, "unexpected": [1]})
        with self.assertRaisesRegex(ValueError, "weight map"):
            self.verify()
        write_shard(file, {**vae, "decoder.conv_in.weight": [512, 3, 3, 16]})
        with self.assertRaisesRegex(ValueError, "dimensions"):
            self.verify()
        write_shard(file, vae)
        with file.open("ab") as stream:
            stream.write(b"x")
        with self.assertRaisesRegex(ValueError, "payload"):
            self.verify()

    def test_malformed_template_metadata_rejected_even_with_a_standalone_file(self):
        self.files.add("tokenizer/chat_template.jinja")
        for value in (" ", 7, [{"name": "default"}], {"default": "ignored"}):
            with self.subTest(value=value), patch.dict(self.tokenizer, chat_template=value):
                with self.assertRaisesRegex(ValueError, "template metadata"):
                    self.inspect()

    def test_static_qwen_prompt_ignores_repository_templates_and_keeps_literal_braces(self):
        prompt = "a poster reading {{ trial }} and {label}"
        expected = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        for family, key, ending in (("flux2-klein-4b", "qwen3", "<think>\n\n</think>\n\n"),
                                    ("z-image-turbo", "z_image", "")):
            with self.subTest(family=family):
                raw = SimpleNamespace(chat_template="{% malformed template")
                wrapper = SimpleNamespace(template=None, use_chat_template=True, tokenizer=raw)
                model = Mock(bits=4, tokenizers={key: wrapper})
                constructor = Mock(return_value=model)
                modules = {"mflux.callbacks.instances.memory_saver": SimpleNamespace(MemorySaver=Mock()),
                           "mflux.models.flux2.variants": SimpleNamespace(Flux2Klein=constructor),
                           "mflux.models.z_image.variants": SimpleNamespace(ZImage=constructor)}
                with patch.dict(sys.modules, modules), patch.dict(os.environ):
                    mflux.load_model(self.folder, family, 4)
                    self.assertIsNone(raw.chat_template)
                    self.assertFalse(wrapper.use_chat_template)
                    self.assertEqual(wrapper.template.format(prompt), expected + ending)
                    model.tokenizers.clear()
                    with self.assertRaisesRegex(ValueError, "prompt tokenizer"):
                        mflux.load_model(self.folder, family, 4)

    def test_loader_uses_fixed_local_constructors_and_checks_loaded_precision(self):
        config, saver = Mock(), Mock()
        flux, z_image = Mock(), Mock()
        modules = {"mflux.models.common.config": None,
                   "mflux.callbacks.instances.memory_saver": SimpleNamespace(MemorySaver=saver),
                   "mflux.models.flux2.variants": SimpleNamespace(Flux2Klein=flux),
                   "mflux.models.z_image.variants": SimpleNamespace(ZImage=z_image)}
        with patch.dict(sys.modules, modules), patch.dict(os.environ, HF_HUB_OFFLINE="0"):
            for family, constructor in (("flux2-klein-4b", flux), ("z-image-turbo", z_image)):
                constructor.return_value.bits = 4
                model = mflux.load_model(self.folder, family, 4)
                constructor.assert_called_once_with(model_path=str(self.folder))
                model.callbacks.register.assert_called_once_with(saver.return_value)
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
            sys.modules["mflux.models.common.config"] = SimpleNamespace(ModelConfig=config)
            for family, constructor, factory in (("flux2-klein-base-4b", flux, config.flux2_klein_base_4b),
                                                 ("z-image", z_image, config.z_image)):
                mflux.load_model(self.folder, family, 4)
                constructor.assert_called_with(model_path=str(self.folder), model_config=factory.return_value)
            with self.assertRaisesRegex(ValueError, "8-bit"):
                mflux.load_model(self.folder, "flux2-klein-4b", 8)
            with self.assertRaisesRegex(ValueError, "Unsupported MFLUX family"):
                mflux.load_model(self.folder, "owner/unknown", 4)

    def test_reference_batch_uses_native_edit_once_and_keeps_the_encoders(self):
        edit, saver, text = Mock(), Mock(), Mock()
        model = edit.return_value
        model.bits = 4
        model.generate_image.side_effect = [SimpleNamespace(image=1), SimpleNamespace(image=2)]
        modules = {"mflux.models.flux2.variants": SimpleNamespace(Flux2KleinEdit=edit, Flux2Klein=text),
                   "mflux.callbacks.instances.memory_saver": SimpleNamespace(MemorySaver=saver)}
        refs = (self.folder / "one.png", self.folder / "two.png")
        with patch.dict(sys.modules, modules), patch.dict(os.environ):
            render = mflux.renderer(self.folder, "flux2-klein-4b", 4, "scene", width=384, height=256,
                                    steps=4, guidance=1.0, count=2, references=refs)
            self.assertEqual([render(0), render(1)], [1, 2])
        text.assert_not_called()
        edit.assert_called_once_with(model_path=str(self.folder))
        saver.assert_called_once_with(model, keep_transformer=True, keep_text_encoder=True, num_seeds=2)
        for seed, call in enumerate(model.generate_image.call_args_list):
            self.assertEqual(call.kwargs, dict(prompt="scene", seed=seed, width=384, height=256,
                                               num_inference_steps=4, guidance=1.0, image_paths=list(refs)))

    def test_image_denoising_strength_retains_source_and_at_least_one_step(self):
        for steps in range(2, 101):
            for strength in (0.5, 0.75, 1):
                skipped = int(steps * mflux._image_strength(steps, strength))
                self.assertEqual(steps - skipped, min(steps - 1, int(steps * strength)))
        source = self.folder / "image.png"
        with patch.object(mflux, "load_model") as load, patch("axiom_mflux_lora.apply_lora") as apply:
            adapter = self.folder / "adapter.safetensors"
            render = mflux.renderer(self.folder, "z-image", 4, "scene", width=512, height=384,
                                    steps=8, guidance=4, image=source, strength=0.75,
                                    negative_prompt="text", lora=adapter, lora_scale=0.7)
            render(100)
            apply.assert_called_once_with(load.return_value.transformer, "z-image", adapter, 0.7)
            options = load.return_value.generate_image.call_args.kwargs
            self.assertEqual(options["image_path"], source)
            self.assertEqual(int(options["image_strength"] * 8), 2)
            self.assertEqual(options["negative_prompt"], "text")

    def test_unsupported_edits_fail_before_model_initialization(self):
        source = self.folder / "image.png"
        for family, options in [
            ("flux2-klein-4b", dict(image=source, strength=0.5, steps=1)),
            ("flux2-klein-4b", dict(image=source, strength=0.2)),
            ("flux2-klein-4b", dict(image=source, references=(source,))),
            ("flux2-klein-4b", dict(strength=1.0)),
            ("flux2-klein-base-4b", dict(negative_prompt="text", guidance=3)),
            ("z-image-turbo", dict(negative_prompt="text")),
            ("z-image", dict(negative_prompt="text")),
            ("z-image", dict(references=(source,))),
        ]:
            with self.subTest(family=family, options=options), self.assertRaises(ValueError):
                mflux.renderer(self.folder, family, 4, "scene",
                               **{"width": 256, "height": 256, "steps": 4, "guidance": 1, **options})


if __name__ == "__main__":
    unittest.main()
