"""CPU checks for the opt-in last-block trial, without MLX or installed weights."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from model.nano.tokenizer import ASSISTANT,BOS,EOS,USER
from model.nano11.sources import digest
from model.nano16 import language,language_data as data


class LanguageTrial(unittest.TestCase):
    def test_only_answer_and_eos_are_targets(self):
        turns = [[BOS,USER,21,20,ASSISTANT,4,5,EOS],[BOS,USER,8,ASSISTANT,9,EOS]]
        tokens,mask = data.masked(turns)
        self.assertEqual(tokens[:,1:][mask.astype(bool)].tolist(),[4,5,EOS,9,EOS])
        self.assertEqual(tokens[:,:-1][mask.astype(bool)].tolist(),[ASSISTANT,4,5,ASSISTANT,9])
        with self.assertRaises(ValueError):
            next(data.batches(turns))

    def test_selection_pairs(self):
        rows = sorted(data.development(),key=lambda r:r[0])
        self.assertEqual(len({q for _,q,_ in rows}),64)
        for (k,_,a),(kind,_,b) in zip(rows[::2],rows[1::2],strict=True):
            self.assertEqual(k,kind)
            self.assertNotEqual(json.loads(a),json.loads(b))
        self.assertEqual(language.delta({2,3},{1,3,4}),dict(before=2,after=3,gains=2,losses=1))

    def test_require_expected_weights_before_any_update(self):
        model = SimpleNamespace(layers=[Mock(),Mock()])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder/language.FILE
            path.write_bytes(b"trial")
            sha = digest(path)
            path.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                language.apply_trial(model,sha,folder)
            model.layers[-1].load_weights.assert_not_called()
            path.write_bytes(b"trial")
            language.apply_trial(model,sha,folder)
            model.layers[-1].load_weights.assert_called_once_with(str(path),strict=True)
            model.layers[0].load_weights.assert_not_called()
