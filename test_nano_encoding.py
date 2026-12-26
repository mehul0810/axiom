"""Parity and fail-closed checks for Nano's CPU text batching."""
import unittest
from unittest.mock import Mock

import numpy as np

from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER, Tokenizer
from model.nano_lab.encoding import encode_pairs


class EncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer()

    def test_matches_scalar_and_preserves_order_across_batches(self):
        pairs = [(f"કોડ <USER> {i} 🙂\nA\u0301", f'{{"例":{i}}}\tأهلاً\r\n') for i in range(517)]
        for pair, row in zip(pairs, encode_pairs(self.tok, iter(pairs)), strict=True):
            q, a = map(self.tok.encode, pair)
            self.assertEqual(row.dtype, np.uint16)
            self.assertEqual(row.tolist(), [BOS, USER, *q, ASSISTANT, *a, EOS])
        self.assertEqual(list(encode_pairs(self.tok, [])), [])

    def test_no_truncation(self):
        text = "hello " * 2500
        row = next(encode_pairs(self.tok, [(text, "answer")]))
        self.assertEqual(row.tolist()[2:row.tolist().index(ASSISTANT)], self.tok.encode(text))

    def test_invalid_pairs_stop_batch_before_first_yield(self):
        for bad in ["", "  ", "a\0b", "\x7f", "x\u0090", "\ud800", None, 23]:
            for pair in [(bad, "a"), ("q", bad)]:
                with self.subTest(pair=pair), self.assertRaises(ValueError):
                    next(encode_pairs(self.tok, [("q", "a"), pair]))
        for pair in ["ab", None, ("q",), ("q", "a", "other")]:
            with self.assertRaises(ValueError):
                next(encode_pairs(self.tok, [pair]))

    def test_role_collision_is_rejected(self):
        tok = Tokenizer()
        tok.ids[0] = USER
        with self.assertRaisesRegex(ValueError, "role"):
            next(encode_pairs(tok, [("q", "a")]))

    def test_round_trip_failure_is_rejected(self):
        tok = Mock(ids=self.tok.ids, bpe=Mock(wraps=self.tok.bpe))
        tok.bpe.decode_batch.return_value = ["q", "different"]
        with self.assertRaisesRegex(ValueError, "round trip"):
            next(encode_pairs(tok, [("q", "a")]))
