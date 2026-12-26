"""Training-only optimizer comparisons with no model download."""
import os
import unittest

import numpy as np

from model.nano.tokenizer import ASSISTANT as A, BOS as B, EOS as E, USER as U
from model.nano_lab import engine, train
from model.nano11.train import weights


class StudyTests(unittest.TestCase):
    def test_role_boundaries(self):
        x = np.array([[B,U,3,A,4,5,E,B,U,2,A,6,E,B]],np.uint16)
        mask = engine.labels(x)
        np.testing.assert_array_equal(mask, weights(x,0.))
        idx,valid = engine.selection(mask)
        self.assertEqual(len(idx),128)
        np.testing.assert_array_equal(x[:,1:].ravel()[idx[valid==1]], [4,5,E,6,E])
        for invalid in ([B,U,3,A,4,B,E], [U,3,A,4], [B,A,4,E], [B,U,4,E]):
            with self.assertRaises(ValueError):
                engine.labels(np.array([invalid],np.uint16))

    def test_projection_refuses_loss_changes(self):
        for mask in ([0.,0.],[.2,1.],[1.,float("nan")]):
            with self.assertRaises(ValueError):
                engine.selection(np.array([mask]))
        for n in (1,127,128,129,512):
            idx,valid = engine.selection(np.ones((2,n)))
            np.testing.assert_array_equal(idx[valid==1],np.arange(n*2))

    def test_resume_rejects_counter_drift(self):
        data = np.array([[B,U,3,A,4,E]]*8,np.uint16)
        meta = dict(spec=dict(total=2),blocks=[{}],answers=16,targets=40)
        train.verify_start(data,meta,1)
        for key in ("answers","targets"):
            with self.assertRaises(ValueError):
                train.verify_start(data,dict(meta,**{key:0}),1)

    @unittest.skipUnless(os.getenv("AXIOM_TEST_NANO_GPU")=="1","requires local Nano GPU")
    def test_projection_and_gradient_match(self):
        from axiom_resources import model_session
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten
        from model.nano.engine import Engine, loss

        with model_session("training",mode="eco"):
            net = Engine().net
            engine.initialize(net)
            batch = train.load()[:8]
            mask = engine.labels(batch)
            b = mx.array(batch)
            dense,g = nn.value_and_grad(net,loss)(net,b,mx.array(mask))
            compact,h = nn.value_and_grad(net,engine.projected_loss)(
                net,b,*map(mx.array,engine.selection(mask)))
            self.assertAlmostEqual(dense.item(),compact.item(),places=3)
            first,second = dict(tree_flatten(g)),dict(tree_flatten(h))
            self.assertEqual(first.keys(),second.keys())
            diff = sum(mx.sum(mx.square(x-second[k])) for k,x in first.items())
            norm = sum(mx.sum(mx.square(x)) for x in first.values())
            self.assertLess((diff/norm).item()**.5,.01)
