"""CPU-only admission, reproducibility, consent to abstain, and routing boundaries."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from model.nano36 import decoder, evidence, features as f, prepare, runtime, train
from evals import nano36_generate as generator


class Curriculum(unittest.TestCase):
    def test_paired_missing_interventions(self):
        rows = list(evidence.curriculum())
        self.assertEqual(len(rows),len({prepare.normal(q) for k,q,a in rows}))
        self.assertEqual(len(rows),9984)
        for i in range(0,5376,2):
            (left,p,ans),(right,q,missing) = rows[i:i+2]
            self.assertEqual((left,right,missing),("supported","missing","unknown"))
            self.assertNotEqual(q,p)
            self.assertIn(ans,f.prior.WORDS.findall(p))
            self.assertNotIn(ans,f.prior.WORDS.findall(q))
            self.assertEqual(p.count("."),q.count("."))
        for i in range(5376,len(rows),2):
            self.assertNotEqual(rows[i][2],rows[i+1][2])

    def test_prompt_only_features_and_slots(self):
        q = "Marta took the bag. Liam took the hat. Who took the bag? If absent say unknown."
        data = [("supported",q,"Marta"),("missing",q,"unknown"),
                ("code","Write process(values).",["filter","3","include","double","sum"])]
        spec = f.lexicon(data)
        rows = f.encode(data,spec)
        self.assertNotIn("double",spec["vocab"])
        for i in (0,1):
            np.testing.assert_array_equal(rows[0][i],rows[1][i])
        self.assertEqual([r[2] for r in rows],[f.READ,f.UNKNOWN,f.PROGRAM])
        for a,b in zip(f.batch(rows,np.random.default_rng(7)),f.batch(rows,np.random.default_rng(7)),strict=True):
            np.testing.assert_array_equal(a,b)
        for invalid in [[("missing","Who won?","unknown")],[("supported",q,"bag")],
                        [("missing",q,None)],[("supported",q,"Lin")]]:
            self.assertRaises(ValueError,f.encode,invalid,spec)

    def test_prefix_and_inference_budgets(self):
        self.assertTrue(decoder.protects_prefix("An",["Anna"]))
        self.assertFalse(decoder.protects_prefix("",["Anna"]))
        self.assertFalse(decoder.protects_prefix("Anna",["Anne"]))
        for rows in ([],[dict(prompt="hello",expected="world")],[dict(prompt="ok")]*1201):
            self.assertRaises(ValueError,generator.check,generator.KEY,rows,32)
        self.assertRaises(ValueError,generator.check,generator.KEY,[dict(prompt="ok")],33)
        self.assertRaises(ValueError,generator.check,"wrong",[dict(prompt="ok")],32)


class Reproducibility(unittest.TestCase):
    def test_one_bit_or_one_step_difference_is_not_a_match(self):
        first = dict(full=dict(losses="a", order="b", weights="c", loss=1.),metrics={"seconds":1})
        train.exact(first,dict(first,metrics={"seconds":2}))
        for field in first["full"]:
            second = deepcopy(first)
            second["full"][field] = 1.+2**-52 if field == "loss" else "other"
            self.assertRaises(ValueError,train.exact,first,second)

    def test_tampering_with_renderer_is_detected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"fixture"
            path.write_text(json.dumps(dict(sources={"renderer":"original"})))
            with patch.object(train.parent,"verify",return_value={}), patch.object(train,"PIN",path), \
                    patch.object(train,"PROOF",path), patch.object(prepare,"PIN",path), \
                    patch.object(prepare,"sources",return_value={"renderer":"edited"}):
                self.assertRaisesRegex(ValueError,"renderer",runtime.identity)

    def test_incomplete_update_or_false_exact_proof(self):
        proof = dict(losses="a",weights="b",order="c",match=True)
        full = dict(losses="a",weights="b",order="c",seed=prepare.SEED,steps=train.EPOCHS,
                    curve=[dict(epoch=i,steps=i,positions=i*100,loss=1.) for i in range(1,train.EPOCHS+1)])
        record = dict(full=full,short=[dict(seed=s,steps=train.STEPS) for s in train.SEEDS])
        runtime.validate(record,proof,12)
        self.assertRaises(ValueError,runtime.validate,record,dict(proof,match=False),12)
        self.assertRaises(ValueError,runtime.validate,record,dict(proof,weights="z"),12)
        full["curve"].pop()
        self.assertRaises(ValueError,runtime.validate,record,proof,12)
