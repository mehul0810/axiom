"""Exercise the Nano 1.3 output vocabulary, training mix and decoder boundaries."""
import json
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

from model.nano import __main__ as nano
from model.nano12 import spans, runtime as previous
from model.nano13 import __main__ as cli, bindings, columns, prepare, structured, train, values as v


class Outputs(unittest.TestCase):
    def test_preserve_typed_targets(self):
        from itertools import islice
        for a,b in islice(structured.records(123),120):
            self.assertNotEqual(a[1],b[1])
            self.assertNotEqual(json.loads(a[2]),json.loads(b[2]))
            for row in (a,b):
                prepare.checked(row)
                with self.assertRaises(ValueError):
                    prepare.checked([*row[:2],"{}",row[3]])

    def test_column_layouts(self):
        from itertools import islice
        for a,b in islice(columns.records(8),100):
            for row in (a,b):
                prepare.checked(row)
                self.assertIn(v.COLUMN,[role for role,_ in row[3]])
                self.assertNotIn(v.KEY,[role for role,_ in row[3]])
            x,y = (json.loads(row[2]) for row in (a,b))
            x,y = x.get("arguments",x),y.get("arguments",y)
            self.assertEqual(x.keys(),y.keys())
            self.assertEqual(sum(x[k]!=y[k] for k in x),1)
        self.assertEqual(self.decode("Ada 03 name pin",v.TEXT,v.TEXT,v.COLUMN,v.COLUMN),
                         '{"name":"Ada","pin":"03"}')
        self.assertEqual(self.decode("name pin Ada 03",v.COLUMN,v.COLUMN,v.TEXT,v.TEXT),
                         '{"name":"Ada","pin":"03"}')
        self.assertEqual(self.decode("name pin Ada",v.COLUMN,v.COLUMN,v.TEXT),"")
        self.assertEqual(self.decode("name pin Ada 03",v.KEY,v.COLUMN,v.TEXT,v.TEXT),"")

    def test_rehearse_unsupported_structures(self):
        self.assertTrue(prepare.needs_generation(("schema","q",'{"a":[1]}')))
        self.assertTrue(prepare.needs_generation(("schema","q","fn(x=1)")))
        self.assertFalse(prepare.needs_generation(("schema","q",'{"a":1}')))

    def decode(self,text,*tags):
        pieces = list(spans.WORD.finditer(text))
        return v.decode(text,pieces,[t if isinstance(t,tuple) else (t,0) for t in tags])

    def test_numeral_precision_and_escaping(self):
        text = 'log note Zoë "Jo" rate -18014398509481984.5'
        reply = self.decode(text,v.TOOL,v.KEY,(v.TEXT,3),0,0,0,v.KEY,(v.NUMBER,3),0,0,0)
        self.assertEqual(reply,'{"name":"log","arguments":{"note":"Zoë \\"Jo\\"","rate":-18014398509481984.5}}')

    def test_malformed_outputs_are_empty(self):
        for q,tags in [("a b",(v.KEY,v.KEY)),("a b",(v.TEXT,v.KEY)),
                       ("a b",(v.KEY,(v.TEXT,1))),("a b",(v.KEY,v.SKIP)),
                       ("a b",(v.KEY,55)),("a b",(v.TOOL,v.TOOL)),
                       ("a b c",((v.KEY,1),v.TEXT,v.TEXT)),
                       ("a 0005",(v.KEY,v.NUMBER)),("a nan",(v.KEY,v.NUMBER)),
                       ("a 1 a 2",(v.KEY,v.NUMBER,v.KEY,v.NUMBER))]:
            self.assertEqual(self.decode(q,*tags),"")

    def test_legacy_cli_and_typed_budget(self):
        with patch.object(nano,"main") as main:
            for arg in (["--check"],["--version","1.2","--check"]):
                cli.main(arg)
                main.assert_called_with(arg)
        tok = nano.Tokenizer()
        ids = nano.prompt_ids(tok,"A label",80)
        model = Mock()
        model.span.return_value = '{"tag":"ÅÆø"}'
        tokens = tok.encode(model.span.return_value)
        for n in (1,len(tokens),len(tokens)+1):
            self.assertEqual(previous.generate_counted(None,model,tok,ids,n),
                             (tok.decode(tokens[:n]),n>len(tokens),n))
        model.span.assert_called_with("A label")

    def test_schedule(self):
        self.assertEqual(train.STEPS,1440)
        self.assertEqual(train.TOTAL,1440)
        for group in (prepare.COPY,prepare.TYPED,prepare.DEFER):
            self.assertEqual(sum(group.values()),train.STEPS*32)


@unittest.skipUnless(os.getenv("AXIOM_TEST_NANO_GPU")=="1","requires local Metal")
class NativeTests(unittest.TestCase):
    def test_mixed_update_and_padding(self):
        import mlx.core as mx
        from axiom_resources import model_session
        from model.nano13 import head
        with model_session("training",mode="eco"):
            engine = train.Engine()
            rows = [next(bindings.records(1))[0],next(structured.records(2))[0],("math","4 + 5?", "9")]
            batch = train.pack([train.encode(r) for r in rows])
            self.assertEqual(batch[3][:,0].tolist(),[head.COPY,head.TYPED,head.GENERATE])
            before = engine.net.words.weight
            self.assertTrue(np.isfinite(engine.step(batch,0)))
            self.assertFalse(mx.array_equal(before,engine.net.words.weight).item())
            mode,span,tags,length = engine.net(*map(mx.array,batch[:3]))
            self.assertEqual(mode.shape,(3,3))
            self.assertEqual(tags.shape[-1],v.ROLES)
            self.assertEqual(length.shape[-1],v.WIDTH)
            limits = batch[2].sum(axis=1)
            for size,logits in zip(limits,np.asarray(span).reshape(3,-1,v.WIDTH)):
                self.assertLess(logits[size-1,1:].max(),-9000)
                self.assertLess(logits[size:].max(),-9000)

    def test_preserve_parent_and_confidence(self):
        import mlx.core as mx
        from axiom_resources import model_session
        from model.nano13 import head
        with model_session("training",mode="eco"):
            text = "Tag: Étoile"
            parent = Mock()
            parent.span.return_value = "previous"
            layer = Mock()
            decoder = head.Decoder(parent,layer)
            self.assertEqual(decoder.span(text),"previous")
            layer.assert_not_called()
            parent.span.return_value = None
            self.assertIsNone(decoder.span("q "*257))
            layer.assert_not_called()
            layer.return_value = (mx.array([[0.,2.,0.]]),None,None,None)
            self.assertIsNone(decoder.span(text))
            mode = mx.array([[0.,10.,0.]])
            layer.return_value = (mode,mx.zeros((1,48)),None,None)
            self.assertIsNone(decoder.span(text))
            layer.return_value = (mode,mx.array([[0.]*32+[10.]]),None,None)
            self.assertEqual(decoder.span(text),"Étoile")
            layer.return_value = (mx.array([[0.,0.,10.]]),None,
                                  mx.zeros((1,32,v.ROLES)),mx.zeros((1,32,v.WIDTH)))
            tok = nano.Tokenizer()
            ids = nano.prompt_ids(tok,text,48)
            with patch.object(nano,"generate_counted",return_value=("prior",True,4)) as old:
                self.assertEqual(previous.generate_counted(mx,decoder,tok,ids,48),("prior",True,4))
                old.assert_called_once_with(mx,parent.language,tok,ids,48)
