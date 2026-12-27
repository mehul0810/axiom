"""Stable log-sum-exp and bounds on the diagnostic."""
import math
import unittest
import numpy as np

from evals.nano36_prose import nll


class Prose(unittest.TestCase):
    def test_shift_and_chunk_boundary(self):
        a = np.tile([0.,1.],(33,1))
        y = np.arange(33)%2
        losses = nll(a,y)
        self.assertEqual(losses,nll(a+1e4,y))
        np.testing.assert_allclose(losses, math.log1p(math.exp(1.))-y,atol=1e-14,rtol=0)

    def test_out_of_bounds_nonfinite_and_incomplete_data(self):
        for x,y in (([[0,1]],[2]),([[0,1]],[-1]),([[np.inf,0]],[0]),([[0,1]],[0,1]),
                    ([[0,1]]*384,[0]*384)):
            self.assertRaises(ValueError,nll,np.array(x),np.array(y))
