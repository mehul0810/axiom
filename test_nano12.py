"""Curriculum and raw decoding contracts for Nano 1.2."""
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

from model.nano import __main__ as nano
from model.nano.tokenizer import Tokenizer
from model.nano12 import runtime, spans, train


class SpanTests(unittest.TestCase):
    def test_preserves_offsets_and_refuses_ambiguous_labels(self):
        q = "Clerk Κύμα\nTicket ID = Xy/74_001-B. Return ticket."
        answer = "Xy/74_001-B"
        row = spans.features(q)
        i,j = spans.target(q,answer,row[0])
        self.assertEqual(q[row[0][i].start():row[0][j].end()],answer)
        for invalid in ("","001-B","t","missing"):
            with self.assertRaises(ValueError):
                spans.target(q,invalid,row[0])
        self.assertIsNone(spans.features("x "*(spans.LIMIT+1)))
        self.assertIsNone(spans.features("  "))
        ids,flags,mask = spans.batch([row,spans.features("A")])
        self.assertEqual(mask.sum(axis=1).tolist(),[len(row[0]),1])
        self.assertEqual(flags.shape[-1],spans.FEATURES)
        self.assertFalse(ids[~mask].any())

    def test_copy_obeys_budget_and_never_sees_answer(self):
        tok = Tokenizer()
        prompt = "A=OAK-71_B"
        span = "OAK-71_B"
        ids = nano.prompt_ids(tok,prompt,96)
        net = Mock()
        net.span.return_value = span
        n = len(tok.encode(span))
        for cap in [1,n,n+1]:
            result = runtime.generate(None,net,tok,ids,cap)
            self.assertEqual(result,(tok.decode(tok.encode(span)[:cap]),cap>n))
        net.span.assert_called_with(prompt)
        net.span.return_value = None
        with patch.object(nano,"generate_counted",return_value=("old",True,2)) as original:
            self.assertEqual(runtime.generate(None,net,tok,ids,4),("old",True))
            original.assert_called_once_with(None,net.language,tok,ids,4)

    @unittest.skipUnless(os.getenv("AXIOM_TEST_NANO_GPU")=="1","requires local Metal")
    def test_update_and_padding(self):
        import mlx.core as mx
        from axiom_resources import model_session
        from model.nano12 import pointer
        with model_session("training", mode="eco"):
            engine = train.Engine()
            rows = [spans.features(x) for x in ["Aa: 41","Bb: 53"]]
            target = np.array([[2,2],[-1,-1]],np.int32)
            before = engine.net.words.weight
            values = spans.batch(rows)
            self.assertTrue(np.isfinite(engine.step((*values,target),0)))
            self.assertFalse(mx.array_equal(before,engine.net.words.weight).item())
            result = engine.net(*map(mx.array,values))
            long = spans.batch(rows+[spans.features("p "*64)])
            other = engine.net(*map(mx.array,long))
            for a,b in zip(result,other):
                self.assertTrue(mx.allclose(a,b[:2,:a.shape[1]] if a.ndim==2 else b[:2],atol=1e-4).item())
            low = pointer.decision((mx.array([-10.]),mx.array([[5.,0.]])))
            self.assertEqual(low.tolist(),[[-1,-1]])
            scores = mx.zeros((1,pointer.MAX_WORDS*3))
            scores[0,pointer.MAX_WORDS+1] = 20
            self.assertEqual(pointer.decision((mx.array([10.]),scores)).tolist(),[[1,2]])
