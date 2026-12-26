"""Matched budgets, one-shot decoding, local export and MLX parity checks."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER, Tokenizer
from model.nano20 import pretrain, runtime as prior
from model.nano21 import __main__ as cli, export, measure, prepare, runtime, train


class Nano21Training(unittest.TestCase):
    def test_prose_has_subject_and_context(self):
        url = "https://simple.wikipedia.org/wiki/River_otter"
        paragraph = "The river otter is a mammal. It often lives beside a stream."
        self.assertTrue(prepare.quality.eligible(url,paragraph))
        self.assertFalse(prepare.quality.eligible("https://simple.wikipedia.org/wiki/Championship_2023",
            "Qualifying began in May 2023. The top teams took part in the final."))
        for text in ("His family lives beside a stream. He feeds an otter.",
                     "A mammal lives beside a stream. The otter likes water.",
                     "The river otter (, also known as a mammal) is small.",
                     "The river otter is native to (North America.",
                     "The river otter lives in a place we know.",
                     "The river otter is the subject of an album.",
                     "The river otter is a small mammal. The river otter is a mammal.",
                     "The river otter is “small. It lives beside the stream.",
                     "The river otter is a animal. It is small.",
                     "The river otter is an small mammal. It swims.",
                     "The final was at the river. The otter came first."):
            with self.subTest(text=text):
                self.assertFalse(prepare.quality.eligible(url,text))

    def test_intact_units_and_exact_fill(self):
        pool = prepare.units(list("abcd"),2)
        self.assertEqual(prepare.select(pool,3,len),["c","d"])
        self.assertEqual(pool,[["a","b"]])
        with self.assertRaises(ValueError):
            prepare.units(list("abc"),2)
        with self.assertRaises(ValueError):
            prepare.select(pool,1,len)
        pool = [0,1,2,3]
        sizes = [70,70,41,90]
        used = prepare.fill(pool,181,sizes)
        self.assertEqual(sorted(used),[0,1,2])
        self.assertEqual(pool,[3])
        with self.assertRaises(ValueError):
            prepare.fill(pool,180,sizes)
        self.assertEqual(sum(train.BUDGET),1_988_826)
        pool = list(range(9))
        self.assertEqual(sorted(prepare.fill(pool,480,[60]*9)),list(range(1,9)))
        self.assertEqual(pool,[0])
        with self.assertRaises(ValueError):
            prepare.fill([],1000,[])

    def test_same_relative_schedule(self):
        for stage,steps in enumerate((692,1067)):
            peak = (pretrain.PEAK,train.recipe.PEAK)[stage]
            total = steps if stage==0 else steps*train.recipe.EPOCHS
            for i in (1,steps//2,steps):
                self.assertAlmostEqual(train.step_rate(stage,i,steps),
                    pretrain.base.rate(i,total)*peak/pretrain.base.PEAK)

    def test_validation_split_bound_to_fit(self):
        from evals import nano21_language as diagnostic
        pin = dict(arms={"revised":{"data":"frozen"}},lessons={"validation":{"earlier":1}})
        data = {"dev":[["earlier","a","b"]]}
        with patch.object(prepare,"read",return_value=(data,pin["lessons"])), \
                patch.object(diagnostic,"digest",return_value="frozen") as digest:
            self.assertEqual(diagnostic.validation_split(pin),data["dev"])
            digest.return_value = "different"
            with self.assertRaises(ValueError):
                diagnostic.validation_split(pin)
            digest.return_value = "frozen"
            data["dev"].clear()
            with self.assertRaises(ValueError):
                diagnostic.validation_split(pin)

    def test_export_screens_prose_and_prompts(self):
        tok = Tokenizer()
        text = "The project continues."
        ids = tok.encode(text)
        held = Mock()
        for func,row in ((pretrain.batch,[BOS,*ids,EOS]),
                         (train.masked,[BOS,USER,*ids,ASSISTANT,*ids,EOS])):
            blocks = [[(func,[np.array(row)])]]
            held.matches.return_value = True
            with self.assertRaises(ValueError):
                export.screen(blocks,held,tok)
            held.matches.assert_called_with(text)
            held.matches.return_value = False
            export.screen(blocks,held,tok)
            with patch.object(export,"reviewed",return_value=True),self.assertRaises(ValueError):
                export.screen(blocks,held,tok)


class Nano21Runtime(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()
        self.ids = runtime.nano.prompt_ids(self.tok,"Implement f(x) in Python.",64)
        self.net = Mock()

    def generate(self,limit=64,**kwargs):
        return runtime.generate_counted(None,self.net,self.tok,self.ids,limit,**kwargs)

    def test_explicit_versions_and_missing_package(self):
        from model.nano20 import __main__ as old
        with patch.object(old,"main") as parent:
            for args in (["--check"],["--version","2.0","--check"]):
                cli.main(args)
                parent.assert_called_with(args)
            with tempfile.TemporaryDirectory() as td,patch.object(runtime,"EXPORT",Path(td)):
                for key in ("2.1","2.1-lm"):
                    with self.assertRaisesRegex(ValueError,"not installed"):
                        cli.main(["--version",key,"--check"])
            self.assertEqual(parent.call_count,2)

    def test_one_sample_and_prefix_budget(self):
        header = "def f(x):"
        prefix = self.tok.encode(header)
        self.net.decide.return_value = ("header",header)
        with patch.object(runtime.nano,"generate_counted") as sample,patch.object(prior,"generate_counted") as old:
            self.assertEqual(self.generate(len(prefix)),(header,False,len(prefix),"header"))
            sample.assert_not_called()
            sample.return_value = ("\n    return x + 1",True,7)
            self.assertEqual(self.generate(),(header+sample.return_value[0],True,len(prefix)+7,"header"))
            sample.assert_called_once_with(None,self.net.language,self.tok,self.ids+prefix,64-len(prefix))
            sample.reset_mock()
            sample.return_value = ("\n    import os",True,5)
            self.assertEqual(self.generate(),("Unable to produce a valid function.",True,len(prefix)+5,"header"))
            sample.assert_called_once()
            old.assert_not_called()

    def test_raw_and_prior_paths_isolated(self):
        with patch.object(runtime.nano,"generate_counted",return_value=("new",True,2)) as sample, \
                patch.object(prior,"generate_counted",return_value=("old",True,2,"language")) as old:
            self.assertEqual(self.generate(raw=True),("new",True,2,"language"))
            self.net.decide.assert_not_called()
            self.net.decide.return_value = ("fallback",None)
            self.assertEqual(self.generate(),("old",True,2,"fallback"))
            self.net.decide.return_value = ("instruction","A long list of words")
            self.assertEqual(self.generate(1)[1:],(False,1,"instruction"))
            sample.assert_called_once_with(None,self.net.language,self.tok,self.ids,64)
            old.assert_called_once_with(None,self.net.previous,self.tok,self.ids,64)

    @unittest.skipUnless(os.getenv("AXIOM_TEST_NANO_GPU")=="1","Local MLX checkpoints required")
    def test_inference_casts_and_changed_weights(self):
        from axiom_resources import model_session
        import mlx.core as mx
        with model_session("benchmark",mode="eco"):
            pin = runtime.verify(raw=True)
            full = runtime.load(raw=True,compact=False)
            compact = runtime.load(raw=True)
            self.assertIsNone(compact.previous)
            sizes = measure.parameters(mx,dict(full=full.language,compact=compact.language))
            self.assertLess(sizes["compact"],.51*sizes["full"])
            original = mx.load(str(pretrain.parent.EXPORT/train.WEIGHTS))
            self.assertNotEqual(pin["weights"],pin["arms"]["control"]["stages"][-1]["sha256"])
            for name,value in pretrain.state(mx,full.language).items():
                self.assertTrue(mx.isfinite(value).all().item(),name)
                self.assertFalse(mx.array_equal(value,original[name]).item(),name)
