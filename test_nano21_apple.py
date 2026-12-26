"""CPU checks for Nano 2.1 precision, loading order and dependency integrity."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from model.nano11.sources import digest
from model.nano20 import runtime
from model.nano21 import apple


class LoaderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "model.safetensors"
        self.path.write_bytes(b"original")
        self.sha = digest(self.path)
        self.core = SimpleNamespace(float16=np.float16, float32=np.float32, eval=Mock())
        self.decoder = Mock()
        self.enterContext(patch.dict(sys.modules, {
            "mlx": SimpleNamespace(core=self.core),
            "mlx.core": self.core,
            "mlx.utils": SimpleNamespace(tree_flatten=lambda params: list(params.items())),
            "model.nano.model": SimpleNamespace(Decoder=self.decoder),
        }))
        self.net = self.decoder.return_value
        self.net.count.return_value = 65_389_057
        self.source = {"embed.weight": np.array([[1.1251, -2.213]], np.float32),
                       "norm.weight": np.array([1.00001, 1.00002], np.float32),
                       "recall.gate": np.array([-2.121], np.float32),
                       "recall.null": np.ones((1, 1, 4), np.float32)}

        def load_weights(data, *, strict):
            self.assertTrue(strict)
            if isinstance(data, str):
                self.assertEqual(data, str(self.path))
                data = self.source
            self.net.parameters.return_value = dict(data)

        self.net.load_weights.side_effect = load_weights

    def test_precast_matches_forward_cast_and_preserves_other_tensors(self):
        original = apple.language(self.path, self.sha, compact=False).parameters()
        self.decoder.assert_called_once_with("fp16")
        self.net.load_weights.assert_called_once_with(str(self.path), strict=True)
        compact = apple.language(self.path, self.sha).parameters()
        self.assertEqual(compact.keys(), original.keys())
        for key, value in original.items():
            if value.ndim == 2:
                self.assertEqual(compact[key].dtype, np.float16)
                np.testing.assert_array_equal(compact[key], value.astype(np.float16))
            else:
                self.assertIs(compact[key], value)
        self.assertEqual(self.net.eval.call_count, 2)
        self.assertEqual(self.core.eval.call_count, 2)

    def test_bad_pin_before_load_and_changed_file_during_evaluation(self):
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            apple.language(self.path, "0" * 64)
        self.decoder.assert_not_called()
        self.core.eval.side_effect = lambda _: self.path.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "changed while loading"):
            apple.language(self.path, self.sha)

    def test_parameter_count_and_nonmatrix_precision(self):
        self.net.count.return_value -= 1
        with self.assertRaisesRegex(ValueError, "parameters"):
            apple.language(self.path, self.sha)
        self.net.count.return_value += 1
        self.source["norm.weight"] = self.source["norm.weight"].astype(np.float16)
        with self.assertRaisesRegex(ValueError, "parameters"):
            apple.language(self.path, self.sha)

    def legacy(self, hash_file):
        def verify():
            if hash_file(self.path) != self.sha:
                raise ValueError("Bad dependency")
            return {"weights": self.sha}

        def load():
            verify()
            verify()
            return self.net

        pin = self.path.with_name("candidate.json")
        if not pin.exists():
            pin.write_text("{}")
        return SimpleNamespace(PIN=pin, verify=verify, load=load)

    def test_one_hash_per_pass_and_no_reuse_between_loads(self):
        with patch.object(apple, "_legacy_runtime", self.legacy), patch.object(
                apple, "digest", wraps=digest) as hashed:
            for i in (1, 2):
                self.assertIs(apple.previous(), self.net)
                visits = Counter(call.args[0] for call in hashed.call_args_list)
                self.assertEqual(visits[self.path], i * 2)
                self.assertEqual(visits[self.path.with_name("candidate.json")], i * 2)
        self.assertEqual(self.core.eval.call_count, 2)

    def test_changed_dependency_at_materialization_fails_closed(self):
        self.core.eval.side_effect = lambda _: self.path.write_bytes(b"modified")
        with patch.object(apple, "_legacy_runtime", self.legacy):
            with self.assertRaisesRegex(ValueError, "Bad dependency"):
                apple.previous()

    def test_replacement_with_same_bytes_inside_a_pass_is_rejected(self):
        with patch.object(apple, "_legacy_runtime", self.legacy):
            with self.assertRaisesRegex(ValueError, "changed while loading"):
                with apple._snapshot() as (legacy, _):
                    replacement = self.path.with_suffix(".new")
                    replacement.write_bytes(self.path.read_bytes())
                    replacement.replace(self.path)
                    legacy.verify()


class LegacyTests(unittest.TestCase):
    def test_private_runtime_preserves_load_code_defaults_and_decoder_classes(self):
        local = apple._legacy_runtime(Mock())
        self.assertIs(runtime.digest, digest)
        self.assertIsNot(local.digest, runtime.digest)
        self.assertIs(local.prior.guard.runtime, local.prior.prior)
        for original, bound in ((runtime, local), (runtime.prior, local.prior),
                                (runtime.prior.prior.previous, local.prior.prior.previous)):
            self.assertIsNot(original, bound)
            self.assertIs(original.load.__code__, bound.load.__code__)
            self.assertEqual(original.load.__kwdefaults__, bound.load.__kwdefaults__)
            self.assertIs(original.digest, digest)
            self.assertIs(bound.digest, local.digest)
        self.assertIs(local.Decoder, runtime.Decoder)

    @unittest.skipUnless((runtime.EXPORT / runtime.WEIGHTS).is_file(), "local Nano 2.0 export required")
    def test_installed_tree_hashes_each_file_once_without_mlx(self):
        with patch.object(apple, "digest", wraps=digest) as hashed:
            self.assertEqual(apple.verify_previous(), json.loads(runtime.PIN.read_text()))
        paths = [call.args[0] for call in hashed.call_args_list]
        self.assertEqual(len(set(paths)), len(paths))
        self.assertEqual({p.parent.name for p in paths if p.suffix == ".safetensors"},
                         {"1.7", "1.7-bridge", "1.8", "1.9", "2.0"})
