"""Capacity checks across the public library and the offline load path."""

import contextlib
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import axiom_discovery as discovery
import axiom_import as importer
import axiom_memory as memory
import axiom_model_manager as manager
import axiom_models as registry
import axiom_resources as resources
import test_image_library
import test_model_import
import test_model_manager

GIB = memory.GIB


class CapacityTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.ram = stack.enter_context(patch.object(resources, "unified_memory_gb", return_value=16))
        stack.enter_context(patch.object(manager.shutil, "disk_usage", return_value=SimpleNamespace(free=50 * GIB)))

    def library(self, fixture):
        case = fixture()
        self.addCleanup(case.doCleanups)
        case.setUp()
        return case

    def test_cache_accounts_for_grouped_heads_and_partial_configs(self):
        config = dict(num_key_value_heads=4, num_hidden_layers=32, num_attention_heads=16, hidden_size=4096)
        self.assertEqual(memory.kv_bytes_per_token({"text_config": config}), 131072)
        config["head_dim"] = 128
        self.assertEqual(memory.kv_bytes_per_token(config), 65536)
        self.assertEqual(memory.kv_bytes_per_token({}), memory.FALLBACK_KV)
        with self.assertRaisesRegex(ValueError, "num_key_value_heads"):
            memory.kv_bytes_per_token({**config, "num_key_value_heads": -1})

    @staticmethod
    def hybrid(**changes):
        text = dict(num_hidden_layers=40, full_attention_interval=4, num_attention_heads=16,
                    head_dim=256, num_key_value_heads=2, linear_conv_kernel_dim=4,
                    linear_num_key_heads=16, linear_num_value_heads=32,
                    linear_key_head_dim=128, linear_value_head_dim=128,
                    num_experts=256, num_experts_per_tok=8, max_position_embeddings=262144)
        return {"model_type": "qwen3_5_moe", "text_config": {**text, **changes}}

    def test_dense_and_sparse_hybrids_reserve_recurrent_and_decoder_state(self):
        moe = memory.cache_budget(self.hybrid())
        self.assertEqual((moe.full_layers, moe.linear_layers, moe.per_token), (10, 30, 20480))
        self.assertEqual(moe.fixed, 30 * (4 * 32 * 128 * 128 + 2 * 3 * 8192))
        self.assertEqual(moe.bytes_for(16384, "text"), 799866880)
        self.assertEqual(moe.bytes_for(257, "vision"), moe.fixed + 512 * moe.per_token)
        dense = self.hybrid(num_hidden_layers=64, num_key_value_heads=4, linear_num_value_heads=48)
        dense["model_type"] = "qwen3_5"
        self.assertEqual(memory.cache_budget(dense).bytes_for(16384, "text"), 2455371776)
        self.ram.return_value = 32
        plan = memory.plan_model(20418622319, "text", context=16384, cache=moe)
        self.assertEqual(plan.required, 20418622319 + 2 * GIB + plan.cache_bytes)
        self.assertEqual(plan.context, 16384)
        self.ram.return_value = 16
        with self.assertRaisesRegex(ValueError, "12 GiB budget"):
            memory.plan_model(20418622319, "text", context=16384, cache=moe)

    def test_hybrid_layout_is_validated_before_reducing_kv_estimate(self):
        for change in (dict(layer_types=["linear_attention"] * 40), dict(full_attention_interval=0),
                       dict(full_attention_interval=41), dict(linear_num_key_heads=3),
                       dict(linear_conv_kernel_dim=False), dict(linear_conv_kernel_dim=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                memory.cache_budget(self.hybrid(**change))
        partial = self.hybrid(linear_conv_kernel_dim=None)
        self.assertEqual(memory.kv_bytes_per_token(partial), 40 * 2 * 256 * 4)
        partial["model_type"] = "qwen3"
        self.assertEqual(memory.cache_budget(partial).linear_layers, 0)

    def test_managed_and_imported_models_use_same_layout_without_serializing_estimates(self):
        case = self.library(test_model_manager.ModelLibraryTests)
        config = json.dumps(self.hybrid()).encode()
        case.files["config.json"] = config
        manager.install(case.repo, alias="managed")
        local = registry.LOCAL / "export"
        test_model_import.write_files(local, {**case.files, "model.safetensors": test_image_library.tensor()})
        importer.import_model(local, alias="copied")
        for key in ("managed", "copied"):
            self.assertNotIn("cache", registry._read_install(key))
            _, _, spec = registry.resolve_model_path(key, capability="chat")
            self.assertEqual(spec["max_context"], 16384)
            row = next(row for row in registry.list_models() if row["key"] == key)
            info = discovery._local(row, "text", (None, None), verify=True)
            self.assertEqual(info["cache_bytes"], 799866880)
            self.assertEqual(info["working_set_bytes"], info["size_bytes"] + 2 * GIB + 799866880)

    def test_budget_scales_down_context_without_increasing_model_limit(self):
        self.assertEqual(memory.plan_model(6 * GIB, "text", context=16384).context, 16384)
        self.assertEqual(memory.plan_model(7 * GIB, "text", context=16384).context, 8192)
        self.assertEqual(memory.plan_model(9 * GIB, "text", context=16384).context, 4096)
        self.assertEqual(memory.plan_model(9 * GIB, "text", context=2048).context, 2048)
        for kind in ("text", "vision", "training"):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "12 GiB budget"):
                memory.plan_model(9 * GIB + 1, kind, context=16384)
        self.ram.return_value = None
        self.assertIn("assuming 16 GiB", memory.plan_model(3 * GIB, "text").describe())
        self.ram.return_value = 32
        self.assertEqual(memory.plan_model(9 * GIB, "text", context=16384).context, 16384)

    def test_oversize_text_and_vision_stop_before_transfer(self):
        case = self.library(test_model_manager.ModelLibraryTests)
        for kind in ("text", "vision"):
            if kind == "vision":
                case.files.update({"preprocessor_config.json": b"{}",
                                   "config.json": b'{"model_type":"qwen2_5_vl","vision_config":{"depth":4}}'})
            plan = case.plan(case.repo, kind=kind)
            plan["files"]["model.safetensors"]["size"] = 24 * GIB
            plan["size"] = manager.hub.manifest_size(plan["files"])
            case.api.side_effect = None
            case.api.return_value = plan
            for preview in (True, False):
                with self.subTest(kind=kind, preview=preview), self.assertRaisesRegex(ValueError, "12 GiB budget"):
                    manager.install(case.repo, kind=kind, dry_run=preview)
            self.assertNotIn("model.safetensors", case.transfers)
            self.assertFalse(registry.LIBRARY.exists())

    def test_image_download_uses_intended_size(self):
        case = self.library(test_image_library.ImageLibraryTests)
        case.sizes[test_image_library.UNET] = int(8.2 * GIB)
        with self.assertRaisesRegex(ValueError, "--width"):
            case.install(dry_run=True)
        with self.assertRaisesRegex(ValueError, "multiples"):
            case.install(dry_run=True, width=387)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            case.install(dry_run=True, width=384, height=384)
        self.assertIn("384x384: 11.76 GiB of a 12 GiB budget", out.getvalue())
        case.assert_no_weights()

    def test_smaller_host_checks_installed_models_without_breaking_verify(self):
        case = self.library(test_model_manager.ModelLibraryTests)
        case.files["config.json"] = b'{"model_type":"qwen3","max_position_embeddings":16384}'
        with self.assertRaisesRegex(ValueError, "image"):
            manager.install(case.repo, width=256)
        manager.install(case.repo, alias="small")
        self.ram.return_value = 8
        with contextlib.redirect_stderr(io.StringIO()) as notice:
            for task in ("chat", "code", "agent"):
                self.assertEqual(registry.resolve_model_path("small", capability=task)[2]["max_context"], 4096)
        self.assertIn("4096 tokens", notice.getvalue())
        self.ram.return_value = 6
        with self.assertRaisesRegex(ValueError, "budget"):
            registry.resolve_model_path("small", capability="chat")
        self.assertEqual(registry.resolve_model_path("small")[2]["max_context"], 16384)
        self.ram.return_value = 16
        self.assertEqual(registry.resolve_model_path("small", capability="chat")[2]["max_context"], 16384)
