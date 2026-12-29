"""Offline model imports, including source isolation and interrupted transfers."""

from contextlib import ExitStack, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import axiom_hub as hub
import axiom_import as importer
import axiom_model_manager as manager
import axiom_models as registry
import axiom_resources
from test_image_library import image_files, tensor
from test_mflux import fixture, write_shard

WEIGHT = "model.safetensors"
INDEX = "model.safetensors.index.json"


def write_files(folder, files):
    for name, content in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


class ImportTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        local = self.root / "local"
        stack.enter_context(patch.multiple(registry, LOCAL=local, MODELS_DIR=local / "qwen-models",
                                           LIBRARY=local / "models", DEFAULTS=local / "defaults.json"))
        stack.enter_context(patch.object(axiom_resources, "unified_memory_gb", return_value=16))
        self.hub = stack.enter_context(patch.object(hub, "_hub", side_effect=AssertionError("Unexpected network")))
        self.out = stack.enter_context(redirect_stdout(io.StringIO()))
        self.source = self.root / "my private model"
        self.files = {
            "config.json": b'{"model_type":"qwen3","max_position_embeddings":8192}',
            "tokenizer_config.json": b'{"chat_template":"{{ messages }}"}',
            "tokenizer.json": b'{}',
            WEIGHT: tensor(),
            INDEX: json.dumps({"weight_map": {"weight": WEIGHT}}).encode(),
        }
        write_files(self.source, self.files)
        self.target = registry.LIBRARY / "mine"
        self.snapshot = self.target / "snapshot"

    def install(self, **options):
        return importer.import_model(self.source, alias="mine", **options)

    def test_cli_offline_import_copy_and_selection(self):
        write_files(self.source, {"credentials.json": b'{}', "prototype.py": b'raise RuntimeError()',
                                  "unused.bin": b"ignored", ".env": b"private"})
        with patch.object(sys, "argv", ["models", "import", str(self.source), "--as", "mine", "--dry-run"]):
            manager.main()
        self.assertIn("12 GiB budget", self.out.getvalue())
        self.assertFalse(registry.LOCAL.exists())
        with patch.object(sys, "argv", ["models", "import", str(self.source), "--as", "mine"]):
            manager.main()
        self.assertFalse(registry.DEFAULTS.exists())
        self.assertEqual({p.name for p in self.snapshot.iterdir()}, set(self.files))
        record = registry._read_install("mine")
        self.assertEqual(record["repo"], "local:mine")
        self.assertNotIn("local_preview", record)
        self.assertNotIn(str(self.source), json.dumps(record))
        for name, raw in self.files.items():
            self.assertEqual((self.source / name).read_bytes(), raw)
            self.assertEqual(record["files"][name]["sha256"], hashlib.sha256(raw).hexdigest())
            self.assertFalse(os.path.samefile(self.source / name, self.snapshot / name))
        self.assertEqual(importer.import_model(self.source / WEIGHT, alias="second"), "second")
        self.assertEqual(registry._read_install("second")["revision"], record["revision"])
        (self.source / WEIGHT).write_bytes(b"changed")
        self.assertEqual(registry.set_default("chat", "mine"), "mine")
        for purpose in ("chat", "code", "agent"):
            key, path, spec = registry.resolve_model_path("mine", capability=purpose)
            self.assertEqual((key, path, spec["source"]), ("mine", self.snapshot, "local"))
        with self.assertRaises(ValueError):
            manager.repair("mine")
        with self.assertRaises(ValueError):
            manager.install("mine")
        self.hub.assert_not_called()
        (self.snapshot / WEIGHT).write_bytes(b"damaged")
        with self.assertRaises(ValueError):
            registry.resolve_model_path("mine")

    def test_import_fallback_preserves_independent_weights(self):
        with patch.object(importer, "_clone_weight", return_value=False):
            self.install()
        self.assertFalse((self.source / WEIGHT).samefile(self.snapshot / WEIGHT))
        (self.source / WEIGHT).write_bytes(b"changed")
        self.assertEqual((self.snapshot / WEIGHT).read_bytes(), self.files[WEIGHT])

    @unittest.skipUnless(sys.platform == "darwin", "macOS file cloning")
    def test_clone_is_exclusive_and_independent(self):
        target = self.root / WEIGHT
        with (self.source / WEIGHT).open("rb") as source:
            if not importer._clone_weight(source.fileno(), target):
                self.skipTest("file clone unsupported on test volume")
            self.assertFalse(importer._clone_weight(source.fileno(), target))
        self.assertFalse(target.samefile(self.source / WEIGHT))
        self.assertEqual(target.stat().st_mode & 0o777, 0o600)
        target.write_bytes(b"changed")
        self.assertEqual((self.source / WEIGHT).read_bytes(), self.files[WEIGHT])

    def test_partial_shard_is_rejected_before_renaming(self):
        (self.source / INDEX).unlink()
        shard = self.source / "custom-00001-of-00002.safetensors"
        (self.source / WEIGHT).rename(shard)
        with self.assertRaisesRegex(ValueError, "sharded"):
            importer.import_model(shard, alias="partial")
        self.assertFalse((registry.LIBRARY / "partial").exists())

    def test_idle_reload_rejects_a_replaced_snapshot_or_in_place_edit(self):
        importer.import_model(self.source, alias="first")
        _, path, spec = registry.resolve_model_path("first", capability="chat")
        load = registry.guarded_loader(lambda: "loaded", path, spec)
        self.assertEqual(load(), "loaded")
        moved = path.rename(path.with_name("old"))
        path.mkdir()
        with self.assertRaisesRegex(ValueError, "changed or was removed"):
            load()
        path.rmdir()
        moved.rename(path)
        _, path, spec = registry.resolve_model_path("first", capability="chat")
        weights = path / WEIGHT
        data = weights.read_bytes()
        weights.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "changed or was removed"):
            registry.check_snapshot(path, spec)

    def test_single_named_file_with_sibling_tokenizer_and_config(self):
        (self.source / INDEX).unlink()
        custom = self.source / "fine-tuned.safetensors"
        (self.source / WEIGHT).rename(custom)
        importer.import_model(custom, alias="mine")
        self.assertEqual((self.snapshot / WEIGHT).read_bytes(), custom.read_bytes())
        with self.assertRaisesRegex(ValueError, "--base"):
            importer.import_model(custom, alias="another", kind="image")

    def test_auto_vision_and_dual_purpose_exports(self):
        write_files(self.source, {"preprocessor_config.json": b"{}",
                                  "config.json": b'{"model_type":"qwen2_5_vl","vision_config":{"depth":4}}'})
        self.install()
        self.assertEqual(registry.resolve_model_path("mine", capability="vision")[2]["capabilities"], ["vision"])
        with self.assertRaises(ValueError):
            registry.resolve_model_path("mine", capability="chat")
        (self.source / "config.json").write_text('{"model_type":"qwen3_5","vision_config":{"depth":4}}')
        importer.import_model(self.source, alias="both")
        for purpose in ("chat", "vision"):
            self.assertEqual(registry.resolve_model_path("both", capability=purpose)[0], "both")

    def test_native_granite_and_smolvlm_exports_use_their_configured_architectures(self):
        # Some public Granite 4 and SmolVLM exports use these native backend names.
        for family in ("granite", "granitemoehybrid", "smollm3"):
            with self.subTest(family=family):
                (self.source / "config.json").write_text(json.dumps({"model_type": family}))
                importer.import_model(self.source, alias=family)
                self.assertEqual(registry.resolve_model_path(family, capability="chat")[0], family)
                with self.assertRaises(ValueError):
                    registry.resolve_model_path(family, capability="vision")
        for family in ("idefics3", "smolvlm"):
            with self.subTest(family=family):
                config = {"model_type": family, "vision_config": {"depth": 4}}
                (self.source / "config.json").write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, "image processor"):
                    importer.import_model(self.source, alias=family)
                processor = self.source / "preprocessor_config.json"
                processor.write_text("{}")
                importer.import_model(self.source, alias=family)
                processor.unlink()
                self.assertEqual(registry.resolve_model_path(family, capability="vision")[0], family)
                with self.assertRaises(ValueError):
                    registry.resolve_model_path(family, capability="chat")

    def test_indexed_quantized_mlx_shards(self):
        weights = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
        (self.source / WEIGHT).rename(self.source / weights[0])
        (self.source / INDEX).unlink()
        with self.assertRaisesRegex(ValueError, "Sharded"):
            self.install()
        packed = b'{"packed":{"dtype":"U32","shape":[1],"data_offsets":[0,4]}}'
        packed += b" " * (-len(packed) % 8)
        (self.source / weights[1]).write_bytes(len(packed).to_bytes(8, "little") + packed + b"1234")
        (self.source / INDEX).write_text(json.dumps({"weight_map": dict(zip(("weight", "packed"), weights))}))
        self.install()
        self.assertEqual(registry.resolve_model_path("mine", capability="code")[1], self.snapshot)

    def test_diffusers_variants_and_checker_contract(self):
        self.source = self.root / "sd"
        files = image_files()
        write_files(self.source, {**files, "unet/diffusion_pytorch_model.safetensors": tensor()})
        self.install(width=384, height=384)
        _, path, spec = registry.resolve_model_path("mine", capability="image")
        self.assertEqual((spec["backend"], spec["family"]), ("diffusers", "sd"))
        self.assertEqual({str(p.relative_to(path)) for p in path.rglob("*") if p.is_file()}, set(files))
        index = {**json.loads(files["model_index.json"]), "requires_safety_checker": True}
        (self.source / "model_index.json").write_text(json.dumps(index))
        with self.assertRaisesRegex(ValueError, "checker"):
            importer.import_model(self.source, alias="bad")

    def test_mflux_verified_export(self):
        self.source = self.root / "mflux"
        write_files(self.source, {"tokenizer/tokenizer_config.json":
                                  b'{"tokenizer_class":"Qwen2Tokenizer","chat_template":"{{ messages }}"}',
                                  "tokenizer/tokenizer.json": b"{}"})
        for part, shapes in fixture().items():
            (self.source / part).mkdir()
            (self.source / part / INDEX).write_text(json.dumps({
                "metadata": {"mflux_version": "0.19.0", "quantization_level": 4},
                "weight_map": dict.fromkeys(shapes, "0.safetensors"),
            }))
            write_shard(self.source / part / "0.safetensors", shapes)
        self.install()
        self.assertEqual(registry.resolve_model_path("mine", capability="image")[2]["family"], "flux2-klein-4b")

    def test_catalog_collisions_and_existing_installations(self):
        for alias in ("qwen35-4b", "UPPER", "../outside"):
            with self.subTest(alias=alias), self.assertRaises(ValueError):
                importer.import_model(self.source, alias=alias)
        self.install()
        registry.set_default("chat", "mine")
        original = registry.DEFAULTS.read_bytes()
        (self.source / WEIGHT).unlink()
        with self.assertRaisesRegex(ValueError, "already in use"):
            self.install()
        self.assertEqual(registry.DEFAULTS.read_bytes(), original)
        self.assertEqual(registry.resolve_model_path(capability="chat")[0], "mine")

    def test_invalid_configuration_weights_and_shards(self):
        for name, value in (
            ("config.json", b'{"model_type":"qwen3","text_config":{"model_file":"other.py"}}'),
            ("config.json", b'{"model_type":[]}'),
            ("config.json", b'{"model_type":"qwen3","auto_map":{"Model":"custom.model"}}'),
            ("tokenizer_config.json", b'{"chat_template":"test","tokenizer_file":"/private/outside"}'),
            ("processor_config.json", b'{"image_processor":{"trust_remote_code":true}}'),
            ("generation_config.json", b'{"configuration_files":["../outside"]}'),
            ("chat_template.jinja", b"   "),
            (WEIGHT, b"not a safetensor"),
            (WEIGHT, tensor()[:-1]),
            (INDEX, b'{"weight_map":{"weight":"../model.safetensors"}}'),
            (INDEX, b'{"weight_map":{"other":"model.safetensors"}}'),
        ):
            target = self.source / name
            target.write_bytes(value)
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                self.install()
            self.assertFalse(self.target.exists())
            target.unlink()
            write_files(self.source, self.files)

    def test_links_and_special_files_are_never_followed(self):
        for action in ("symlink", "hardlink", "fifo"):
            path = self.source / "generation_config.json"
            if action == "symlink":
                path.symlink_to(self.source / "config.json")
            elif action == "hardlink":
                os.link(self.source / "config.json", path)
            else:
                os.mkfifo(path)
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, "links"):
                self.install()
            path.unlink()
        linked = self.root / "linked"
        linked.symlink_to(self.source)
        with self.assertRaisesRegex(ValueError, "symlinks"):
            importer.import_model(linked, alias="mine")
        self.assertFalse(registry.LOCAL.exists())

    def test_capacity_and_disk_fail_before_copying_weights(self):
        with self.assertRaisesRegex(ValueError, "image"):
            self.install(width=384)
        with patch.object(importer.shutil, "disk_usage", return_value=SimpleNamespace(free=1024)), \
                self.assertRaisesRegex(ValueError, "space"):
            self.install()
        with (self.source / WEIGHT).open("r+b") as out:
            out.truncate(24 * 1024**3)
        with self.assertRaisesRegex(ValueError, "12 GiB budget"):
            self.install()
        self.assertFalse(registry.LOCAL.exists())

    def test_disk_space_rechecked_after_acquiring_lock(self):
        with patch.object(importer.shutil, "disk_usage", side_effect=[SimpleNamespace(free=3 * 1024**3),
                                                                     SimpleNamespace(free=1)]), \
                self.assertRaisesRegex(ValueError, "space"):
            self.install()
        self.assertFalse(list(registry.LIBRARY.iterdir()))

    def test_interrupted_and_changed_sources_never_publish(self):
        with patch.object(hub, "verify_files", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.install()
        self.assertFalse(list(registry.LIBRARY.iterdir()))
        verify = hub.verify_files

        def external_edit(*args):
            verify(*args)
            (self.source / WEIGHT).write_bytes(b"external")

        with patch.object(hub, "verify_files", side_effect=external_edit), self.assertRaisesRegex(ValueError, "changed"):
            self.install()
        self.assertEqual((self.source / WEIGHT).read_bytes(), b"external")
        self.assertFalse(list(registry.LIBRARY.iterdir()))


if __name__ == "__main__":
    unittest.main()
