"""Synthetic CPU-only checks of the recovery fit, proposal scope and cache."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


@unittest.skipIf(np is None, "NumPy required for the recovery model")
class RecoveryModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from model.nano.tokenizer import BOS, USER, ASSISTANT, EOS, Tokenizer
        from model.nano34 import recovery, evidence, refit
        cls.roles = BOS, USER, ASSISTANT, EOS
        cls.r, cls.e, cls.fit = recovery, evidence, refit
        cls.tok = Tokenizer()

    @staticmethod
    def programs(two_operands):
        return [("code", f"Multiply by {x} then add {y}.",
                 f"def process(values): return [i * {x} + {y} for i in values]", None)
                for _ in range(24) for x, y in ((2, 3), (3, 2 if two_operands else 3))]

    def test_duplicate_operand_alphabets_must_not_share_a_prediction(self):
        # Both numeric columns use exactly the same token alphabet, but the answers differ.
        meta, weights = self.e.train_text(self.programs(True), self.tok)
        weights["metadata"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
        with TemporaryDirectory() as tmp, patch.object(self.fit, "MODEL", Path(tmp)/"duplicate.npz"):
            np.savez(self.fit.MODEL, **weights)
            with self.assertRaises(ValueError):
                self.r.tensors()

    def test_synthetic_fit_reproduction_and_integrity(self):
        examples = self.programs(False)
        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()), patch.object(self.fit.prepare, "RUN", Path(tmp)),
              patch.multiple(self.fit, FIT=Path(tmp)/"run", MODEL=Path(tmp)/"run"/"residual.npz",
                             PIN=Path(tmp)/"fit.json"),
              patch.object(self.fit, "inputs", return_value={"source": "fixture"}),
              patch.object(self.fit.prepare, "load", return_value=[examples]) as load,
              patch.object(self.e, "learn_attention", return_value=({}, {"examples": 0}))):
            self.fit.fit()
            load.assert_called_once_with()
            first = self.r.verified_fit()
            self.fit.fit(reproduce=True)
            self.assertEqual(self.r.verified_fit(), first)
            with self.assertRaises(FileExistsError):
                self.fit.fit()
            meta, weights = self.r.tensors()
            for _, prompt, answer, _ in examples[:2]:
                predicted = self.e.program(meta, weights, self.e.terms(prompt)[0])
                self.assertEqual(predicted, (*self.tok.encode(answer), self.roles[-1]))
            self.fit.MODEL.write_bytes(b"truncated")
            with self.assertRaises(ValueError):
                self.r.verified_fit()
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            self.e.learn_attention([("join", "Synthetic?", "blue", None)], {})

    def test_prediction_scope_and_abstention(self):
        route = np.array([[0., 1., 0.]])
        decoder = self.r.Decoder(None, dict(routes={}, idf={}), dict(route=route), .70)
        predict = lambda q: decoder.predict(self.tok.encode(q))
        with (patch.object(self.e, "program", return_value=(24, self.roles[-1])) as program,
              patch.object(self.e, "propose", return_value=("silver", .8)) as propose):
            self.assertEqual(predict("A sentence."), ())
            self.assertEqual(predict("What color?"), (*self.tok.encode(" silver"), self.roles[-1]))
            propose.return_value = ("silver", .4)
            self.assertEqual(predict("What color?"), ())
            self.assertEqual(predict("What color? Say unknown when missing."),
                             (*self.tok.encode("unknown"), self.roles[-1]))
            route[0] = [0., 0., 1.]
            self.assertEqual(predict("Multiply by two."), ())
            program.assert_not_called()
            self.assertEqual(predict("Multiply by two and add 3."), (24, self.roles[-1]))
            route[0] = [1., 0., 0.]
            self.assertEqual(predict("Multiply by two and add 3?"), ())
            program.assert_called_once()

    def test_only_prompt_tokens_affect_proposals_and_chunks_match(self):
        bos, user, assistant, eos = self.roles

        def base(x, cache=None, only_last=False):
            seq = x if cache is None else np.concatenate([cache[0][0][0][-1][2], x], axis=1)
            logits = np.full((len(x), 1 if only_last else x.shape[1], 300), -np.log(300.))
            return logits, ((([(None, None, seq)],),),)

        with (patch.dict("sys.modules", {"mlx": SimpleNamespace(core=np), "mlx.core": np}),
              patch.object(self.r.Decoder, "predict", return_value=(12, 13, eos)) as propose):
            net = self.r.Decoder(base, {}, {}, .5)
            x = np.full((4, 260), 7, dtype=np.int32)
            x[:, :2] = [bos, user]
            x[0:2, 5] = assistant
            x[1, 6:] = 23
            x[2, 255] = assistant
            x[3, 257] = assistant
            full, _ = net(x)
            self.assertEqual([call.args[0] for call in propose.call_args_list], [(7,)*3, (7,)*253])
            np.testing.assert_array_equal(full[0], full[1])
            np.testing.assert_allclose(np.exp(full).sum(-1), 1.)
            self.assertEqual(full[0, 5:8].argmax(-1).tolist(), [12, 13, eos])
            self.assertEqual(full[2, 255].argmax(), 12)
            before = base(x)[0]
            np.testing.assert_array_equal(full[:, :5], before[:, :5])
            np.testing.assert_array_equal(full[:, 256:], before[:, 256:])
            np.testing.assert_array_equal(full[3], before[3])
            for last in (False, True):
                for step in (1, 6, 31, 256):
                    cache = None
                    for i in range(0, x.shape[1], step):
                        actual, cache = net(x[:, i:i+step], cache, only_last=last)
                        ref = full[:, i:i+step]
                        np.testing.assert_array_equal(actual, ref[:, -1:] if last else ref)
            for i in range(64):
                net.proposal((i,))
            self.assertLessEqual(net.proposal.cache_info().currsize, 32)
