"""Boundary handling, complete-turn training and prompt-only inference."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from model.nano import __main__ as nano
from model.nano24 import prepare, runtime, train, select
from evals import nano24_collect as collect


class Nano24(unittest.TestCase):
    def setUp(self):
        self.tok = nano.Tokenizer()

    def span(self,text,value,confidence=(.95,.86)):
        pos = prepare.locate(self.tok,text,value)
        self.assertIsNotNone(pos)
        ids = nano.prompt_ids(self.tok,text,384)
        return runtime.extract(text,self.tok,ids,pos,confidence)

    def test_rarest_and_numeric_boundaries(self):
        self.assertEqual(self.span("The bus left at 17:42.","17:42"),"17:42")
        for text,value in (("It was -31 degrees.","31"), ("It was 17:42.","17"),
                           ("It was 17:42.","42"), ("Only $29 left.","29")):
            self.assertIsNone(self.span(text,value))
        self.assertIsNone(self.span("It was September.","September",(.9,.5)))
        self.assertIsNone(self.span("It was September.","September",(.9,float("nan"))))
        with self.assertRaisesRegex(ValueError,"Ambiguous"):
            prepare.locate(self.tok,"Ari sent it to Ari.","Ari")

    def test_short_budget_and_unsupported_requests(self):
        net = runtime.Decoder(None,None,None)
        for q in ("Who signed the original message in this document? "+"🙂"*420,
                  "Who signed the note?\x00","What time is it? Give JSON only.",
                  "What did Kim order? Who ordered lunch?",
                  "Which Python function is shown by this code fragment?"):
            self.assertEqual(net.propose(q),runtime.INHERIT)

    def test_complete_turns_and_schedule(self):
        q,a = "Sylvia moved to the red house. Who moved?","Sylvia"
        row = ("new","house",q,a,*prepare.locate(self.tok,q,a))
        other = ("replay","unknown","Round 3.5 up.","4",-1,-1)
        records = list(prepare.encode([row,other]))
        _,(pivot,start,end) = records[1]
        self.assertEqual((start,end),(pivot,pivot))
        with self.assertRaisesRegex(ValueError,"abstention"):
            list(prepare.encode([(*row[:-2],-1,-1)]))
        records *= 45
        order = list(train.schedule(records))
        for n in range(train.EPOCHS):
            self.assertEqual(sorted(i for epoch,batch in order if n==epoch for i in batch),
                             list(range(len(records))))

    def test_direct_answers_protected(self):
        prior = Mock()
        prior.propose.return_value = ("writing","example")
        self.assertIsNone(runtime.prior_language(prior,"q"))
        prior.propose.return_value = runtime.INHERIT
        prior.parent.decide.return_value = ("program","code")
        self.assertIsNone(runtime.prior_language(prior,"q"))
        prior.parent.decide.return_value = ("fallback",None)
        prior.parent.previous.decide.return_value = ("instruction","value")
        self.assertIsNone(runtime.prior_language(prior,"q"))

    def test_inherited_row_cannot_supply_answer(self):
        groups = dict(test=[dict(id=1,prompt="Who?")])
        row = dict(id=1,prompt_tokens=len(nano.prompt_ids(self.tok,"Who?",384)),route="inherit")
        run = dict(model=collect.KEY,cases=[row],proposals=[None])
        self.assertEqual(collect.validate(groups,run,collect.KEY),dict(test=[row]))
        row["answer"] = "injected"
        with self.assertRaises(ValueError):
            collect.validate(groups,run,collect.KEY)

    def test_selection_preserves_both_development_requirements(self):
        def row(exact,loss):
            return dict(exact=dict(reading=exact),loss=loss)
        start = row(10,1)
        trials = [row(9,.2),row(11,.9),row(13,.95),row(14,1.5)]
        self.assertEqual(select.choose(start,trials),2)
        trials[-1]["loss"] = float("inf")
        with self.assertRaises(ValueError):
            select.choose(start,trials)

    @unittest.skipUnless(os.getenv("AXIOM_TEST_NANO24_MLX")=="1","local Nano weights and Metal required")
    def test_answer_suffix_is_invisible_to_reader(self):
        from axiom_resources import model_session
        import mlx.core as mx
        with model_session("benchmark",mode="eco"):
            mx.set_default_device(mx.gpu)
            net = runtime.load()
            ids = nano.prompt_ids(self.tok,"Two bags were blue and five were red. Which bags were red?",384)
            last = len(ids)-1
            hidden,_ = net.language.hidden(mx.array([ids+[21,22,23],ids+[56,75,81]]))
            scores = net.reader(hidden,mx.array([last,last]))
            self.assertTrue(mx.allclose(scores[0],scores[1],atol=.0001).item())
            self.assertTrue((scores[:,:,last+1:]<-1000).all().item())
