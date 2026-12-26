"""Regression checks for independent training, integration and the installed model."""
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock,patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from evals import nano20_worker
from model.nano import __main__ as nano
from model.nano.tokenizer import ASSISTANT,BOS,EOS,USER
from model.nano11.sources import digest
from model.nano17.prepare import Exclusions
from model.nano20 import corpus,export,pretrain,runtime,train,verify_code


class TrainingTests(unittest.TestCase):
    def test_article_selection(self):
        tok = nano.Tokenizer()
        text = ("During spring a garden receives many visitors. The gardeners bring out young plants "
                "after the last frost and give them enough space to grow long roots in the new beds.")
        self.assertTrue(corpus.eligible(text))
        self.assertFalse(corpus.eligible(text+" Other websites."))
        rows = [("prior",text),("fresh",text),("again",text.replace("beds","plots"))]
        admitted = list(corpus.select(rows,{"prior"},tok,Exclusions(set())))
        self.assertEqual(admitted,[("fresh",tok.encode(text))])
        self.assertEqual(list(corpus.select(rows,set(),tok,Exclusions({text.lower()}))),[])

    def test_whole_documents(self):
        data,valid = pretrain.batch([np.array([BOS,1,EOS]),np.array([BOS,2,3,EOS])])
        self.assertEqual(int(valid.sum()),5)
        self.assertEqual(data[:,1:][valid>0].tolist(),[1,EOS,2,3,EOS])
        for special in (USER,BOS,EOS,ASSISTANT):
            with self.assertRaises(ValueError):
                pretrain.batch([np.array([BOS,special,EOS])])

    def test_schedule_and_objective(self):
        turns = [(i,) for i in range(125)]
        blocks = train.blocks(turns,[(i,) for i in range(2500)],1)
        replay = [i for fn,rows in blocks if fn==pretrain.batch for i in rows]
        self.assertEqual(len(set(replay)),train.PROSE)
        self.assertEqual(sorted(i for fn,rows in blocks if fn==train.masked for i in rows),turns)
        group = {k:dict(loss=1.) for k in ("instruction","program","passage","earlier","prose")}
        self.assertEqual(train.objective(group),1.)
        group["prose"] = dict(loss=2.)
        self.assertAlmostEqual(train.objective(group),1.2)

    def test_oracle_requires_isolation(self):
        with patch.object(verify_code,"run_isolated",side_effect=RuntimeError("isolation unavailable")):
            with self.assertRaisesRegex(RuntimeError,"isolation unavailable"):
                verify_code.check([("def f(x): return x",[((1,),1)]*10)])
        with self.assertRaises(ValueError):
            verify_code.check([("def f(x): return x",[])])

    @unittest.skipUnless(sys.platform=="darwin","macOS execution gate")
    def test_executable_oracle(self):
        examples = [((x,),x+1) for x in range(-5,5)]
        self.assertEqual(verify_code.check([("def f(x): return x+1",examples)])["checks"],10)
        for bad in ("def f(x): return x-1","def f(x): return float(x+1)","def f(x): return 0"):
            with self.assertRaises(ValueError):
                verify_code.check([(bad,examples)])

    def test_invalid_initial_loss(self):
        group = {k:dict(loss=1.) for k in ("instruction","program","passage","earlier","prose")}
        epochs = [dict(epoch=i,dev=dict(group,loss=1.)) for i in (1,2)]
        for score in (float("nan"),float("inf"),2.):
            with self.assertRaises(ValueError):
                export.selection(dict(initial=dict(group,loss=score),epochs=epochs,selected=1))

    def test_keep_stability_decision(self):
        from model.nano20 import stability
        data = json.loads((runtime.HERE/"stability.json").read_text())
        self.assertEqual(data["source"],digest(Path(stability.__file__)))
        self.assertEqual(data["parent"],digest(runtime.prior.PIN))
        self.assertEqual(data["selected"],stability.select(data["previous"],data["trials"]))
        self.assertEqual(data["selected"],0)
        self.assertEqual(data["checkpoint"],json.loads(runtime.PIN.read_text())["package"]["files"][runtime.WEIGHTS])
        with self.assertRaises(ValueError):
            stability.select(data["previous"],data["trials"][:-1])

    def test_release_pin(self):
        pin = json.loads(runtime.PIN.read_text())
        self.assertEqual(pin["worker"],digest(Path(nano20_worker.__file__)))
        for name,expected in pin["package"]["code"].items():
            self.assertEqual(digest((runtime.HERE.parent if "/" in name else runtime.HERE)/name),expected)
        record = pin["training"]
        self.assertEqual(record["code"],digest(Path(train.__file__)))
        self.assertEqual(record["lessons"]["sources"],train.prepare.sources())
        self.assertEqual(record["prose"]["sources"],pretrain.sources())
        self.assertEqual(record["lessons"]["data"]["gate"]["checks"],64000)
        self.assertEqual(export.selection(record["fit"])["sha256"],pin["package"]["files"][runtime.WEIGHTS])
        with self.assertRaises(ValueError):
            export.selection(dict(record["fit"],selected=3-record["fit"]["selected"]))


class InferenceTests(unittest.TestCase):
    def test_examples_are_literal(self):
        for q in ("Implement f(s): trim.\nassert f('`a') == 'a'",
                  "Implement f(s): trim.\nassert f('a) -> b') == 'a) == b'",
                  "Implement f(x): double it, then square the original value.",
                  "Implement f(x): double it, then square the input value.",
                  "Implement f(x): double it, then square the supplied number.",
                  "Implement f(x): double it; square the input value.",
                  "Implement f(x): double it. Square the supplied number.",
                  "Implement f(x): double it, then\nsquare the input value.",
                  "Write only the body of f(x): double it."):
            with patch.object(runtime.programs,"predict",return_value="unsafe") as predict:
                self.assertIsNone(runtime.program({},q))
                predict.assert_not_called()

    def test_visible_examples_must_agree(self):
        q = ("Implement f(s) from these examples.\n"
             "assert f('one two') == 2\nassert f('three') == 1\nassert f('  ') == 0")
        weights = {"lexicon":{},"programs":[]}
        self.assertEqual(runtime.program(weights,q),"def f(s):\n    return len(s.split())")
        for bad in (q.rsplit("\n",1)[0],q+"\nassert f('x') == 5",q.replace("f(s)","f(s, k)"),
                    q.replace("from","to reverse from"),q.replace("'three'","other()"),
                    q.replace("one two","%s test"),q.replace("three","one two"),q+" # expect f('a') == 9",
                    q.replace("assert f","assert g").replace("one two","def g(whatever)"),
                    q.replace("Implement","Write").replace("assert f","assert g").replace("one two","named g")):
            self.assertIsNone(runtime.program(weights,bad))

    def test_no_retry_or_fallback_on_raw(self):
        model = Mock()
        tok = nano.Tokenizer()
        ids = nano.prompt_ids(tok,"Test",16)
        with patch.object(nano,"generate_counted",return_value=("answer",True,2)) as generator:
            self.assertEqual(runtime.generate_counted(None,model,tok,ids,16,raw=True),
                             ("answer",True,2,"language"))
            generator.assert_called_once_with(None,model.language,tok,ids,16)
            model.decide.assert_not_called()
        model.decide.return_value = ("fallback",None)
        with patch.object(runtime.prior,"generate_counted",return_value=("old",True,1,"sequence")) as old:
            self.assertEqual(runtime.generate_counted(None,model,tok,ids,16),("old",True,1,"fallback"))
            old.assert_called_once()
        model.decide.return_value = ("instruction","long word sequence")
        self.assertEqual(runtime.generate_counted(None,model,tok,ids,1)[1:],(False,1,"instruction"))

    @unittest.skipUnless(os.getenv("AXIOM_TEST_NANO_GPU")=="1","MLX and installed checkpoints required")
    def test_every_tensor_and_route(self):
        from axiom_resources import model_session
        from evals import nano20_collect
        import mlx.core as mx
        tok = nano.Tokenizer()
        pin = nano20_worker.checked()
        with model_session("benchmark",mode="eco"):
            net = runtime.load()
            old = pretrain.state(mx,net.previous.language)
            for name,value in pretrain.state(mx,net.language).items():
                self.assertTrue(mx.isfinite(value).all().item(),name)
                self.assertFalse(mx.array_equal(value,old[name]).item(),name)
            for name,cases in nano20_collect.packets():
                rows = nano20_collect.read(name,cases,pin)
                for c,r in zip(cases,rows,strict=True):
                    ids = nano.prompt_ids(tok,c["prompt"],pin["max_tokens"])
                    self.assertEqual(len(ids),r["prompt_tokens"])
                    route,value = net.decide(tok.decode(ids[2:-1]))
                    recorded = r.get(nano20_worker.KEY)
                    if recorded is None:
                        self.assertEqual((name,route),("retention","fallback"))
                    else:
                        self.assertEqual(route,recorded["route"])
                        if value is not None:
                            self.assertEqual(tok.decode(tok.encode(value)[:pin["max_tokens"]]),recorded["answer"])
