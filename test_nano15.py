"""Program order, evidence links, retention weighting and export boundaries."""
from itertools import islice
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from model.nano15 import __main__ as cli
from model.nano15 import batches,development,features as ft,prepare,runtime,train

MATH = ("expressions","20 - (3 * 4)","8",[3,5,0],["*","r-"])
WORD = ("order","Lia beats Rob. Rob beats Jo. Who wins?","Lia",0)
PRIOR = ("original","Name the last letter in cat.","t")


class Supervision(unittest.TestCase):
    def test_pointer_order_and_bounds(self):
        prepare.check(*MATH)
        for bad in (("9",[3,5,0],["*","r-"]),("8",[3,3,0],["*","r-"]),
                    ("8",[3,5,0],["*","-"]),("8",[3,5,0],["rev","-"]),
                    ("8",[3,5],["*"]),("8",[3,5,-1],["*","r-"])):
            with self.assertRaises(ValueError):
                prepare.check(*MATH[:2],*bad)
        for words,ops in ((["14","0","2"],["//","+"]),(["990","3","7"],["+","+"]),
                          (["42","21","8"],["*","+"]),(["1000","2","3"],["-","-"])):
            with self.assertRaises(ValueError):
                prepare.trace(words,[0,1,2],ops)
        prepare.check(*WORD)
        with self.assertRaises(ValueError):
            prepare.check("order",WORD[1],"Rob",4)

    def test_no_answer_or_literal_identity_in_inputs(self):
        for a,b in ((MATH,("expressions","21 - (6 * 2)","9",MATH[3],MATH[4])),
                    (WORD,("order",WORD[1],"Jo",6))):
            x,y = (batches.pack([batches.sample(row,False)]) for row in (a,b))
            for p,q in zip(x[:4],y[:4],strict=True):
                np.testing.assert_array_equal(p,q)
        _,y,cells = batches.sample(MATH,False)
        self.assertEqual(y,[ft.NUMBER,0,3,5,0,0,2,5,0,0,1,ft.NUMBER])
        self.assertEqual(len(cells),6)

    def test_agreement_teaches_preservation(self):
        for row in (PRIOR,MATH,WORD):
            old,matched = (batches.sample(row,hit)[1] for hit in (False,True))
            self.assertEqual(old[:10],matched[:10])
            self.assertEqual(matched[-1],ft.KEEP)
            self.assertEqual(old[-1],old[0])
        self.assertGreater(batches.sample(PRIOR,True)[1][10],batches.sample(PRIOR,False)[1][10])

    def test_unicode_links_and_padding(self):
        data = ft.encode("Zoë saw Ada. Zoë smiled at Ada.")
        self.assertEqual(data[3].tolist(),[4,1,7,3,0,5,6,2,8])
        _,_,links,mask = ft.inputs([data,ft.encode("cat")])
        self.assertEqual(links.shape,mask.shape)
        self.assertEqual(mask.sum(),10)
        self.assertIsNone(ft.encode("x "*257))
        self.assertIsNone(ft.encode(" "))

    def test_original_units_and_verified_answers(self):
        from model.nano15 import problems,links
        for pair in islice(problems.groups("stories",14),500):
            for q,_,_,_ in pair:
                self.assertNotIn("each at most",q)
                for event in q.split(". ")[1:]:
                    if "?" not in event and any(c.isdigit() for c in event) and "worth" not in event:
                        self.assertTrue(set(event.split()) & set(problems._ITEMS),event)
        for pair in islice(links.groups("reading",19),150):
            for q,a,i in pair:
                self.assertNotIn("picked the case",q)
                self.assertNotIn("case chosen",q)
                self.assertNotIn("has a home in",q)
                prepare.check("reading",q,a,i)

    def test_epoch_and_recovery_order(self):
        self.assertEqual(len({q for _,q,_ in development.cases()}),200)
        self.assertEqual(train.CHECKS[-1],train.TOTAL)
        self.assertEqual(train.TOTAL,4126)
        def fake(epoch,start):
            return ((epoch,i) for i in range(start,batches.STEPS))
        with patch.object(batches,"stream",side_effect=fake):
            full = list(train.stream(0))
            for i in (0,*train.CHECKS):
                self.assertEqual(list(train.stream(i)),full[i:])

    def test_original_dispatch_and_integrity(self):
        with patch("model.nano14.__main__.main") as original:
            for args in (["--check"],["--version","1.3","--check"],["--version","1.4","--check"]):
                cli.main(args)
                original.assert_called_with(args)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"meta.json").write_text(json.dumps({"spec":{"parent":"wrong"}}))
            with self.assertRaises(ValueError):
                runtime.verify(folder)


@unittest.skipUnless(os.getenv("AXIOM_TEST_NANO_GPU")=="1","requires local Metal")
class Native(unittest.TestCase):
    def test_training_and_resumption(self):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from axiom_resources import model_session
        from model.nano import checkpoint
        from model.nano15 import head
        with model_session("training",mode="eco"):
            mx.set_cache_limit(256*1024**2)
            parent = runtime.parent()
            three = ("stories","4 + 6 - 2 + 1","9",[0,2,4,6],["+","-","+"])
            batch = batches.pack([batches.sample(row,False) for row in (MATH,WORD,PRIOR,three)])
            engine = train.Engine()
            before = [reader.select.weight for reader in engine.net.readers]
            self.assertTrue(np.isfinite(engine.step(batch,0)))
            for i,r in enumerate(engine.net.readers):
                self.assertFalse(mx.array_equal(r.select.weight,before[i]).item())
            net = head.Decoder(parent,engine.net)
            self.assertEqual(runtime.verify_parent(net),runtime.PARENT_TENSORS)
            with patch.object(type(parent),"span",return_value="unchanged"):
                self.assertEqual(net.span(MATH[1]),"unchanged")
            with patch.object(type(parent),"span",return_value=None):
                self.assertIsNone(net.span("4 + 7"))
                self.assertIsNone(net.span("x "*257))
                data = ft.encode(MATH[1])
                plan = (ft.NUMBER,(3,5,0),(2,5))
                with patch.object(head,"interpret",side_effect=[plan,None]):
                    self.assertIsNone(net.span(MATH[1]))
                with patch.object(head,"interpret",return_value=plan):
                    self.assertEqual(net.span(MATH[1]),"8")
                self.assertIsNone(head.answer(data,plan,[[-1,0]]*8600))
            with tempfile.TemporaryDirectory() as tmp:
                spec = train.signature()
                meta = dict(spec=spec,params=sum(p.size for _,p in tree_flatten(engine.net.parameters())),
                            validation=[dict(step=1)],elapsed=0.,pauses=0)
                checkpoint.save(Path(tmp),engine,meta)
                other = train.Engine()
                checkpoint.restore(Path(tmp),other,spec)
                self.assertEqual(other.opt.step.item(),1)
                resumed = other.step(batch,1)
                self.assertTrue(np.isfinite(resumed))
                self.assertAlmostEqual(engine.step(batch,1),resumed,places=4)
                np.testing.assert_allclose(np.asarray(other.net.cells.weight),np.asarray(engine.net.cells.weight),atol=1e-6)
