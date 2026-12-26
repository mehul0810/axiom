"""Validate the 1.4 training labels, model boundaries and optimizer ownership."""
from itertools import islice
import json
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from model.nano import __main__ as nano
from model.nano12 import spans
from model.nano14 import __main__ as cli
from model.nano14 import batches,development,digits,features,layout,prepare,runtime,structured,train


class Supervision(unittest.TestCase):
    def test_transducer_requires_learned_digits(self):
        table = [(-1,-1)]*digits.STATES
        for values,ops,key in [([100,9],["-"],"91"),([27,8,4],["*","+"],"220"),
                               ([396,17],["//"],"23"),([396,17],["%"],"5"),
                               ([109,20,5],["-","*"],"445"),([13,0],["*"],"0")]:
            result,cells = batches.targets(values,ops)
            self.assertEqual(result,key)
            for i,r,c in cells:
                self.assertIn(table[i],[(-1,-1),(r,c)])
                table[i] = (r,c)
            self.assertEqual(digits.predict(table,values,ops),key)
        for values,ops in [([7,0],["//"]),([7,0],["%"]),([30,21],["*"]),
                           ([0,1],["-"]),([1000,2],["+"]),([11,11],["?"])]:
            self.assertIsNone(digits.predict(table,values,ops))
        self.assertIsNone(digits.predict([(-1,-1)]*digits.STATES,[27,8],["*"]))

    def test_all_digit_indices_are_disjoint_except_shared_division(self):
        entries = set()
        for op,operands,carries in [("+",range(10),2),("-",range(10),2),
                                    ("*",range(21),20),("//",range(1,21),20)]:
            for a in range(10):
                for b in operands:
                    for c in range(carries):
                        index = digits.state(op,a,b,c)
                        self.assertNotIn(index,entries)
                        entries.add(index)
                        if op=="//":
                            self.assertEqual(index,digits.state("%",a,b,c))
        self.assertEqual(entries,set(range(digits.STATES)))

    def test_output_schema_and_array_order(self):
        form = ("Return JSON. ",", ","=", '"',"",0)
        fields = dict(note=dict(city="Zürich",code="003"),ids=[1,None,False,"003"],active=True)
        for wrapper in [None,("save_log",layout.CALL),("save_log",layout.TOOL)]:
            q,a,tags = structured.render(fields,wrapper,form)
            expected = fields
            if wrapper:
                expected = (dict(tool="save_log",args=fields) if wrapper[1]==layout.CALL
                            else dict(name="save_log",arguments=fields))
            self.assertEqual(a,layout.compact(expected))
            prepare.check(("typed",q,a,tags))
            with self.assertRaises(ValueError):
                prepare.check(("typed",q,"{}",tags))

    def test_typed_interventions_and_strict_decoding(self):
        roles = set()
        for pair in islice(structured.records(400),500):
            self.assertNotEqual(pair[0][0],pair[1][0])
            self.assertNotEqual(json.loads(pair[0][1]),json.loads(pair[1][1]))
            for q,a,tags in pair:
                prepare.check(("typed",q,a,tags))
                roles.update(r for r,_ in tags)
        self.assertEqual(roles,set(range(layout.ROLES)))
        v = layout
        for text,tags in [("x 7 x 6",[v.KEY,v.NUMBER,v.KEY,v.NUMBER]),
                          ("x NaN",[v.KEY,v.NUMBER]),("x 01",[v.KEY,v.NUMBER]),
                          ("x",[v.OBJECT]),("x y",[v.TOOL,v.CALL]),
                          ("id city 2",[v.COLUMN,v.COLUMN,v.TEXT]),("x",[v.ARRAY])]:
            self.assertIsNone(v.decode(text,list(spans.WORD.finditer(text)),[(r,0) for r in tags]))

    def test_inconsistent_numeric_targets_rejected(self):
        case = ("number","Add 5 and 7","12",[1,3],["+"])
        prepare.check(case)
        for bad in [("13",[1,3],["+"]),("12",[1,1],["+"]),("12",[-1,3],["+"]),
                    ("12",[1,3],[]),("12",[1,3],["-"])]:
            with self.assertRaises(ValueError):
                prepare.check((*case[:2],*bad))

    def test_splits_and_schedule(self):
        self.assertEqual(len({q for _,q,_ in development.cases()}),128)
        self.assertEqual(sum(prepare.BUDGET.values()),25_000_000)
        self.assertEqual(len(set(train.CHECKS)),4)
        self.assertEqual(train.CHECKS[-1],train.TOTAL)
        self.assertTrue((train.TOTAL-1)*batches.BATCH<batches.size()<=train.TOTAL*batches.BATCH)

    def test_only_user_text_is_encoded(self):
        tok = nano.Tokenizer()
        for text in ("猫","naïve 前.","x+7","école"):
            row,ids,offsets = features.encode(tok,text)
            self.assertEqual(ids.tolist(),nano.prompt_ids(tok,text,96)[:-1])
            self.assertEqual(offsets[-1],len(ids)-1)
            self.assertTrue(np.all(np.diff(offsets)>=0))
        self.assertIsNone(features.encode(tok,"x "*257))
        one = batches.sample(tok,["reading","span","A or B?","A"])
        two = batches.sample(tok,["reading","span","A or B?","B"])
        a,b = (batches.pack([r]) for r in (one,two))
        for x,y in zip(a[:5],b[:5]):
            np.testing.assert_array_equal(x,y)
        self.assertNotEqual(a[5][0,1],b[5][0,1])

    def test_legacy_dispatch_and_export_guard(self):
        with patch("model.nano13.__main__.main") as old:
            for args in (["--check"],["--version","1.3","--check"]):
                cli.main(args)
                old.assert_called_with(args)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"model.safetensors").write_bytes(b"incomplete")
            (folder/"meta.json").write_text(json.dumps({"spec":{"parent":"unexpected"}}))
            with self.assertRaises(ValueError):
                runtime.verify(folder)


@unittest.skipUnless(os.getenv("AXIOM_TEST_NANO_GPU")=="1","requires local Metal")
class Native(unittest.TestCase):
    def test_frozen_layers_adapter_update_and_restore(self):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from axiom_resources import model_session
        from model.nano import checkpoint
        from model.nano14 import head
        with model_session("training",mode="eco"):
            parent = runtime.parent()
            tok = nano.Tokenizer()
            first = ("math","number","Add 4 and 7","11",[1,3],["+"])
            typed = ("structured","typed",*next(structured.records(33))[0])
            batch = batches.pack([batches.sample(tok,row) for row in (
                first,typed,("reading","span","See Ada.","Ada"),("rehearsal","defer","Sort B A","A B"))])
            engine = train.Engine(parent.language)
            before = engine.net.adapter.up.weight
            value = engine.step(batch,0)
            self.assertTrue(np.isfinite(value))
            self.assertFalse(mx.array_equal(before,engine.net.adapter.up.weight).item())
            self.assertEqual(digits.predict(engine.net.transitions(),[4,7],["+"]),"11")
            decoder = head.Decoder(parent,engine.net)
            self.assertEqual(runtime.verify_parent(decoder),runtime.PARENT_TENSORS)
            with patch.object(type(parent),"span",return_value="preserved"):
                self.assertEqual(decoder.span("Which field?"),"preserved")
            self.assertIsNone(decoder.span("abc "*257))
            with tempfile.TemporaryDirectory() as tmp:
                spec = train.signature()
                meta = dict(spec=spec,params=sum(p.size for _,p in tree_flatten(engine.net.parameters())),
                            validation=[dict(step=1)],elapsed=0.,pauses=0)
                checkpoint.save(Path(tmp),engine,meta)
                fresh = train.Engine(parent.language)
                checkpoint.restore(Path(tmp),fresh,spec)
                self.assertEqual(fresh.opt.step.item(),1)
                self.assertTrue(mx.array_equal(fresh.net.adapter.up.weight,engine.net.adapter.up.weight).item())
                self.assertTrue(np.isfinite(fresh.step(batch,1)))
