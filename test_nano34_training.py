"""Run real array indexing, pointer masks and cache logic with deterministic CPU stand-ins."""
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


def softmax(x, axis):
    y = np.exp(x - x.max(axis, keepdims=True))
    return y / y.sum(axis, keepdims=True)


class Scatter:
    """Emulate MLX indexed addition for the small synthetic vocabulary."""
    def __init__(self, array):
        self.array = array

    def __getitem__(self, index):
        self.index = index
        return self

    def add(self, values):
        np.add.at(self.array, self.index, values)
        return self.array


@unittest.skipIf(np is None, "NumPy needed for CPU stand-ins")
class JointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER, Tokenizer
        from model.nano34 import prepare, train
        cls.roles = BOS, USER, ASSISTANT, EOS
        cls.prepare, cls.train, cls.tok = prepare, train, Tokenizer()
        root = Path(__file__).parent / "model"
        mx = SimpleNamespace(**dict(vars(np), softmax=softmax,
                                    zeros_like=lambda x: SimpleNamespace(at=Scatter(np.zeros_like(x)))))
        nn = SimpleNamespace(Module=object, silu=lambda x: x)
        with patch.dict("sys.modules", {
            "mlx": SimpleNamespace(core=mx, nn=nn), "mlx.core": mx, "mlx.nn": nn,
            "mlx.utils": SimpleNamespace(tree_flatten=None),
            "model.nano.model": SimpleNamespace(WIDTH=640),
        }) as modules:
            prefix = SimpleNamespace(**run_path(str(root / "nano32/network.py")))
            modules["model.nano32.network"] = prefix
            reader = SimpleNamespace(**run_path(str(root / "nano33/network.py")))
            modules["model.nano33.network"] = reader
            cls.net = SimpleNamespace(**run_path(str(root / "nano34/network.py"), run_name="model.nano34.network"))
            _, cls.form = prefix.lexical()
            cls.surface = reader.lexical()

    def test_all_dev_and_calibration_answers_and_foils_are_selectable(self):
        _, _, assistant, _ = self.roles
        # Isolate the true candidate mask from changes in learned scores.
        head = SimpleNamespace(_features=self.form, _surface=self.surface,
            features=lambda x, w, k: (np.zeros((*x.shape, 4)), (x == assistant).argmax(-1), None),
            support=lambda x: x, key=lambda x: x, context=lambda x: x, query=lambda x: x,
            refine=lambda x: x[..., :4])
        split = 0
        for part, total in (("calibration", 512), ("dev", 384)):
            rows = self.prepare.align(self.prepare.load(part))[0]
            self.assertEqual(len(rows), total)
            self.train.check_starts(rows)
            ids = np.zeros((total, max(len(r[0]) for r in rows)), dtype=np.int32)
            for i, (seq, *_) in enumerate(rows):
                ids[i, :len(seq)] = seq
            _, boundary, _, logits = self.net.Joint.encode(head, ids, None)
            for i, (seq, n, source, mode, foil) in enumerate(rows):
                self.assertEqual((boundary[i], mode), (n, self.prepare.READ))
                self.assertEqual((logits[i, source], logits[i, foil]), (0, 0))
                self.assertTrue(np.all(logits[i, n:] < -1e4))
                split += self.tok.decode([seq[source]]) == " "
                end = source + 1
                while end < n and self.tok.decode([seq[end]]).isalpha():
                    end += 1
                np.testing.assert_array_equal(seq[source:end], seq[n+1:-1])
        self.assertGreater(split, 0, "Expect an answer beginning with a standalone space")
        invalid = seq.copy()
        invalid[source] = self.tok.encode("x")[0]
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            self.train.check_starts([(invalid, n, source, mode, foil)])

    def test_four_training_modes_and_supervision_boundaries(self):
        p = self.prepare
        bos, user, assistant, eos = self.roles
        prefix = [bos, user, 2, 3, 4, assistant]
        rows = [(np.array(prefix + tail), 5, src, mode, foil) for tail, src, mode, foil in (
            ([], -1, p.PRESERVE, -1), ([2, eos], 2, p.READ, 4),
            ([10, 11, eos], -1, p.WRITE, -1), ([12, eos], -1, p.MISSING, -1))]
        symbols = self.train.alphabet(rows)
        self.assertEqual(symbols, [10, 11, 12, eos])
        ids, pos, labels, mask, mode, source, foil, keep = self.train.batch(
            rows, symbols, SimpleNamespace(random=np.zeros))
        self.assertEqual(mode.tolist(), [p.PRESERVE, p.READ, p.WRITE, p.MISSING])
        self.assertEqual((source.tolist(), foil.tolist()), ([-1, 2, -1, -1], [-1, 4, -1, -1]))
        self.assertFalse(ids[:2, 6:].any())
        self.assertEqual(mask.sum(1).tolist(), [0, 0, 3, 2])
        self.assertEqual(pos[mask > 0].tolist(), [5, 6, 7, 5, 6])
        self.assertEqual(labels[mask > 0].tolist(), [0, 1, 3, 2, 3])
        self.assertEqual(np.argwhere(keep == 0).tolist(), [[1, 2], [1, 3], [1, 4]])
        for src, rival in ((-1, 4), (5, 4), (2, 2), (2, 1), (2, 6)):
            with self.assertRaisesRegex(ValueError, "Invalid evidence"):
                self.train.batch([(rows[1][0], 5, src, p.READ, rival)], symbols, np.random.default_rng(8))

    def test_comparison_uses_both_outcomes_and_finite_evidence(self):
        probabilities = np.array([[1., 0.], [.5, .5]])
        x = self.net.evidence_features(np, probabilities, np.array([2, 1]), np.array([.1, .95]), np.array([1, 1]))
        np.testing.assert_allclose(x, [[1., 1., 0., .1, 0.], [1., .5, np.log(2), .95, 1.]])
        w = self.train.fit_preference(x, [1, 0])
        self.assertEqual(w, self.train.fit_preference(x, [1, 0]))
        self.assertEqual((x @ w > 0).tolist(), [True, False])
        with self.assertRaises(ValueError):
            self.train.fit_preference(x, [1, 1])
        x[0, 2] = np.inf
        with self.assertRaises(ValueError):
            self.train.fit_preference(x, [1, 0])

    def test_causal_chunked_generation_and_first_token_protection(self):
        bos, user, assistant, eos = self.roles

        def base(x, cache=None, only_last=False):
            self.assertFalse(only_last)
            tokens = x if cache is None else np.concatenate([cache[0][0][0][-1][2], x], axis=1)
            b, t = x.shape
            scores = np.full((b, t, 300), -18.)
            scores[np.arange(b)[:, None], np.arange(t), x % 8 + 10] = 2.
            return np.log(softmax(scores, -1)), ((([(None, None, tokens)],),),)

        def encode(ids, weights):
            b, t = ids.shape
            logits = np.full((b, t), -1e9)
            logits[:, min(2, t-1)] = 0.
            modes = np.eye(4)[np.arange(b) % 4] * 50.
            return ids[..., None], (ids == assistant).argmax(-1), modes, logits

        surface = np.zeros((300, 5))
        surface[[6, 8], 3] = 1.  # only these two are word continuations
        update = SimpleNamespace(encode=encode, _symbols=np.array([2, 7, 11]), _surface=surface,
                                 write=lambda h: np.eye(3)[h[..., 0] % 3] * 20)
        net = SimpleNamespace(base=base, embeddings=None, update=update, comparison=np.array([.5, 0, 0, 0, -1]))
        call = self.net.Decoder.__call__
        x = np.full((8, 275), 22, dtype=np.int32)
        x[:, :6] = [bos, user, 4, 6, 8, 21]
        x[1, 2] = 13  # protect this parent start, even if later top tokens disagree
        ends = np.array([6, 7, 8, 8, 54, 89, 254, 260])
        x[np.arange(8), ends] = assistant
        full, _ = call(net, x)
        reference = base(x)[0]
        before = np.arange(x.shape[1]) < ends[:, None]
        np.testing.assert_array_equal(full[before], reference[before])
        np.testing.assert_array_equal(full[:, 256:], reference[:, 256:])
        np.testing.assert_array_equal(full[1], reference[1])
        self.assertEqual(full[5, 89:93].argmax(-1).tolist(), [4, 6, 8, eos])
        self.assertEqual(full[2, 8].argmax(), 7)
        self.assertEqual(full[3, 8].argmax(), 7)
        np.testing.assert_allclose(np.exp(full).sum(-1), 1.)
        changed = np.where(before | (x == assistant), x, 57)
        initial = before | (x == assistant)
        np.testing.assert_array_equal(full[initial], call(net, changed)[0][initial])
        for last in (True, False):
            for width in (1, 8, 63, 256):
                cache = None
                for i in range(0, x.shape[1], width):
                    result, cache = call(net, x[:, i:i+width], cache, only_last=last)
                    expected = full[:, i:i+width]
                    np.testing.assert_array_equal(result, expected[:, -1:] if last else expected)
