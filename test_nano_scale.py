"""CPU controls for the matched scratch probe. No assessment or training data."""
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from model.nano_lab import scale


class ByteTokens:
    @staticmethod
    def encode(text):
        return list(text.encode())

    @staticmethod
    def decode(ids):
        return bytes(ids).decode()


class ScaleProbe(unittest.TestCase):
    def test_isolated_configs_match_tied_embedding_block_and_recall_counts(self):
        for key in scale.ARMS:
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                arm = scale.stage(folder, key)
                path = folder / "nano_probe/config.json"
                v, w, h, k, layers, hidden = json.loads(path.read_text())
                block = 2*w + w*(w + 2*w*k//h) + w*w + 3*w*hidden
                recall = w + w*128*4 + 257
                self.assertEqual(arm["params"], v*w + layers*block + recall + w)
                if key != "296m":
                    expected = scale.public_worker.CHECKPOINTS["axiom" + key[:-1]][2]
                    self.assertEqual(arm["config_sha256"], expected)
                self.assertFalse(list(folder.rglob("*.safetensors")))

    @patch.object(scale, "GOALS", {"prose": 5, "text_dev": 3})
    def test_ordered_whole_documents_include_one_eos_and_utf8_bytes(self):
        packet = dict(prose=["ab", "café", "unused"], text_dev=["犬", "unused"])
        rows, info = scale.select(packet, ByteTokens)
        self.assertEqual(rows["prose"], [list(b"ab"), list("café".encode())])
        self.assertEqual(info["prose"]["targets"], 9)
        self.assertEqual(info["prose"]["bytes"], 7)
        self.assertEqual(info["text_dev"]["targets"], 4)
        self.assertEqual(info["text_dev"]["bytes"], 3)
        for changes in (dict(prose=["ab"]), dict(prose=["x"*255]),
                        dict(text_dev=["  CAFÉ  "]), dict(prose=["ab", "ab"])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                scale.select(dict(packet, **changes), ByteTokens)

    @unittest.skipUnless(find_spec("numpy"), "NumPy required for training arrays")
    def test_masks_exclude_padding_and_separate_documents_even_on_tail(self):
        rows = [[12], [11, 27], [15], [100], [9]*254]
        first, last = scale.batches(rows, 256, 257)
        x, mask, n = first
        self.assertEqual(n, 9)
        self.assertEqual(x[:, 1:][mask > 0].tolist(), [12, 257, 11, 27, 257, 15, 257, 100, 257])
        x, mask, n = last
        self.assertEqual(n, 255)
        self.assertEqual(x[0, -1], 257)
        self.assertFalse(mask[1:].any())

    def test_ce_uses_real_token_counts_and_refuses_nonfinite_results(self):
        batches = [(None, None, 3), (None, None, 1)]
        planner = Mock()
        result = scale.measure(batches, planner, lambda i, x, m: [1., 5.][i])
        self.assertEqual(result["targets"], 4)
        self.assertEqual(result["ce"], 2.)
        planner.before_load.assert_called_once()
        with self.assertRaises(ArithmeticError):
            scale.measure(batches, planner, lambda *args: float("nan"))

    @patch.object(scale.subprocess, "run")
    def test_failed_arm_preserves_earlier_negative_result_and_stops_later_arms(self, run):
        rows = dict(prose=[[12]], text_dev=[[11]])
        inputs = {key: dict(targets=2) for key in rows}
        record = dict(train=dict(targets=2), before=dict(targets=2, ce=8),
                      after=dict(targets=2, ce=9), schedule_sha256="test")
        run.side_effect = [Mock(stdout=json.dumps(record)), subprocess.CalledProcessError(-9, [])]
        report = scale.compare(rows, inputs)
        self.assertEqual(report["failed"], "156m")
        self.assertEqual(report["arms"], {"65m": record})
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            self.assertIn("-IB", call.args[0])
            self.assertEqual(json.loads(call.kwargs["input"]), rows)

    @patch.object(scale.subprocess, "run")
    def test_refuses_different_dev_budgets(self, run):
        run.return_value.stdout = json.dumps(dict(train=dict(targets=5), before=dict(targets=3),
                                                  after=dict(targets=4)))
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            scale.compare({}, dict(prose=dict(targets=5), text_dev=dict(targets=3)))


if __name__ == "__main__":
    unittest.main()
