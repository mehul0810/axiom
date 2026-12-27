"""Exercise the reader's array operations and training labels on CPU only."""
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


@unittest.skipIf(np is None, "NumPy required for CPU array checks")
class ReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER, Tokenizer
        from model.nano33 import train
        cls.roles = BOS, USER, ASSISTANT, EOS
        cls.train = train
        # Run the actual feature and eligibility methods with NumPy. Do not
        # import MLX or leave a stand-in network in the module cache.
        root = Path(__file__).parent / "model"
        nn = SimpleNamespace(Module=object)
        with patch.dict("sys.modules", {
            "mlx": SimpleNamespace(core=np, nn=nn), "mlx.core": np, "mlx.nn": nn,
            "mlx.utils": SimpleNamespace(tree_flatten=None),
            "model.nano.model": SimpleNamespace(WIDTH=640),
        }) as modules:
            prefix = SimpleNamespace(**run_path(str(root / "nano32/network.py")))
            modules["model.nano32.network"] = prefix
            cls.net = SimpleNamespace(**run_path(str(root / "nano33/network.py")))
            cls.keys, cls.form = prefix.lexical()
            cls.surface = cls.net.lexical()
        tok = Tokenizer()
        cls.word, cls.fragment, cls.other, cls.question = (
            tok.encode(text)[0] for text in (" water", "b", "c", "?"))

    def test_copy_rehearsal_and_invalid_foils(self):
        bos, user, assistant, eos = self.roles
        seq = np.array([bos, user, 7, 8, 7, 9, assistant, 7, 9, eos])
        prior = np.array([bos, user, 6, assistant])
        rows = [(seq, 6, 4, 2), (prior, 3, -1, -1)]
        drop = SimpleNamespace(random=np.zeros)
        ids, pos, labels, mask, learn, foil, keep = self.train.batch(rows, drop)
        self.assertEqual(learn.tolist(), [1, 0])
        self.assertEqual(foil.tolist(), [3, 0])
        self.assertEqual(mask.sum(axis=1).tolist(), [3, 0])
        self.assertEqual(pos[mask > 0].tolist(), [6, 7, 8])
        self.assertEqual(labels[mask > 0].tolist(), [5, 6, 0])
        self.assertEqual(ids[0, :len(seq)].tolist(), seq.tolist())
        self.assertEqual(np.flatnonzero(keep[0] == 0).tolist(), [2, 3, 4, 5])
        for bad in (1, 4, 6):
            with self.assertRaisesRegex(ValueError, "competing span"):
                self.train.batch([(seq, 6, 4, bad)], drop)

    def test_eligibility_protects_copied_words_continuations_and_nonempty_stops(self):
        bos, user, assistant, eos = self.roles
        word, piece, other = self.word, self.fragment, self.other
        ids = np.array([[bos, user, word, piece, assistant, other]])
        pos = np.array([[3, 4, 4, 4, 5, 5, 5]])
        top = np.array([[other, word, other, eos, word, piece, eos]])
        allow = self.net.eligible(np, ids, np.array([4]), pos, top, self.surface)
        self.assertEqual(allow.tolist(), [[False, False, True, True, True, False, False]])
        self.assertFalse(self.net.eligible(np, ids, np.array([0]), pos, top, self.surface).any())

    def test_attention_and_prompt_features_ignore_teacher_forced_suffix(self):
        _, _, assistant, _ = self.roles
        masks = []
        def identity(x):
            return x

        reader = SimpleNamespace(_keys=self.keys, _features=self.form, _surface=self.surface,
                                 embed=identity, norm=identity, shape_proj=identity, final=identity,
                                 layers=[lambda x, m: masks.append(m) or x],
                                 support=lambda x: x.sum(axis=-1, keepdims=True))
        weight = np.zeros((len(self.keys), 23))
        for length in (8, 35, 256):
            ids = np.full((3, length), self.word)
            stops = np.array([3, length // 2, length - 2])
            ids[np.arange(3), stops] = assistant
            index = np.arange(length)
            prefix = index <= stops[:, None]
            altered = np.where(prefix, ids, self.question)
            h, boundary, score = self.net.Reader.features(reader, ids, weight)
            changed, _, new_score = self.net.Reader.features(reader, altered, weight)
            np.testing.assert_array_equal(boundary, stops)
            np.testing.assert_array_equal(h[prefix], changed[prefix])
            np.testing.assert_array_equal(score, new_score)
            visible = prefix[:, None, :] | (index[:, None] >= index)
            self.assertEqual(len(masks), 2)
            for mask in masks:
                np.testing.assert_array_equal(mask[:, 0] == 0, visible)
                self.assertTrue((mask[:, 0][~visible] < -1e4).all())
            masks.clear()
