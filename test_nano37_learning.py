"""Regression checks for the unified model and its training protocol."""
from copy import deepcopy
from itertools import islice
import unittest

import numpy as np

from model.nano37 import evidence, features, runtime, train
from model.nano31 import runtime as trunk


class Unified(unittest.TestCase):
    def test_evidence_change_alters_answer_both_ways(self):
        examples = list(islice(evidence.chains(),4))
        self.assertEqual(len(set(a for _,_,a in examples)),4)
        for left,right in zip(examples[::2],examples[1::2],strict=True):
            self.assertEqual(left[1].split("?")[0].splitlines()[-1],right[1].split("?")[0].splitlines()[-1])
            self.assertNotEqual(left[2],right[2])

    def test_ambiguous_or_missing_edge(self):
        columns = [["Ada","Ian"],["red","gold"],["Lima","York"]]
        rows = ["Ada saw red.","Ian saw gold.","Lima was red.","York was gold."]
        self.assertEqual(evidence.resolve("Where was Ada?",rows,columns),"Lima")
        self.assertEqual(evidence.resolve("Who went to York?",rows,columns),"Ian")
        for invalid in (rows[1:],rows+[rows[0]],rows+["No information."]):
            self.assertRaises(ValueError,evidence.resolve,"Where was Ada?",invalid,columns)

    def test_prompt_features_only_and_finite(self):
        rows = list(islice(evidence.chains(),8))
        spec = features.lexicon(rows)
        batch = features.encode(rows,spec)
        assert all(np.isfinite(x[1]).all() for x in batch)
        for (_,q,_), (ids,h,*_) in zip(rows,batch,strict=True):
            _,x,y = features.parse(q,spec["vocab"])
            np.testing.assert_array_equal(ids,x)
            np.testing.assert_array_equal(h,y)
            self.assertEqual(y.shape[1],features.WIDTH)
        self.assertIsNone(features.parse("a "*200,{}))
        self.assertRaises(ValueError,features.encode,[("path2",rows[0][1],"unavailable")],spec)
        for a,b in zip(*(features.batch(batch,np.random.default_rng(31)) for _ in range(2)),strict=True):
            np.testing.assert_array_equal(a,b)

    def test_exact_schedule_and_independent_fit(self):
        self.assertIs(train.parent,trunk)
        curve = [dict(epoch=i,steps=i,positions=5*i,loss=1.) for i in range(1,9)]
        record = dict(short=[dict(seed=s,steps=32) for s in (3701,3702)],
                      full=dict(steps=8,curve=curve,seed=3701,weights="w",order="o",losses="l"))
        proof = dict(weights="w",order="o",losses="l",match=True)
        runtime.validate(record,proof,1)
        for k in ("weights","order","losses"):
            self.assertRaises(ValueError,runtime.validate,record,dict(proof,**{k:"other"}),1)
        train.exact(record,dict(record,metrics=dict(seconds=1)))
        changed = deepcopy(record)
        changed["full"]["curve"][2]["steps"] = 4
        self.assertRaises(ValueError,train.exact,record,changed)
        self.assertRaises(ValueError,runtime.validate,changed,proof,1)
