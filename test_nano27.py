"""Weight-free regression tests for Nano 2.7 eligibility, budgets, fit and reporting."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from evals import nano27 as assessment, nano27_worker as worker, nano27_retention as retention
from model.nano.tokenizer import Tokenizer
from model.nano27 import arithmetic, diagnostics, features, fit, literal, prepare, reading, runtime, selector, train


class Training(unittest.TestCase):
    def test_scene_is_never_shared_between_splits(self):
        for kind,m in prepare.sources().items():
            group = m.examples()
            a,b = prepare.split(group,kind)
            self.assertFalse({group[i]["family"] for i in a} & {group[i]["family"] for i in b})
            self.assertEqual((a,b),prepare.split(group,kind))

    def test_reject_ambiguous_or_invalid_targets(self):
        m = prepare.sources()
        for kind,changes in (("numbers",[dict(expression=[0,0,"+"]),dict(index=-1),dict(facts=[1,1])]),
                             ("language",[dict(answers=["unknown","unknown"]),dict(answers=["xxy","unknown"])])):
            example = m[kind].examples()[0]
            for change in changes:
                with self.assertRaises(ValueError):
                    prepare.render(dict(example,**change),0,kind)

    def test_review_must_match_rendered_content(self):
        with patch.object(prepare.public,"digest",return_value="bad"):
            with self.assertRaisesRegex(ValueError,"Unreviewed"):
                prepare.reviewed()

    def test_small_ranker_orders_options_and_rejects_invalid_groups(self):
        rows = [([{"signal":1},{}],0),([{},{"signal":1}],1)]
        weights,count = fit.optimize(rows)
        self.assertEqual(2,count)
        self.assertGreater(weights["signal"],0.)
        self.assertEqual((weights,count),fit.optimize(rows))
        with self.assertRaises(ValueError):
            fit.optimize([([{}],1)])

    def test_preservation_precedes_fit(self):
        trials = [dict(scale=s,dev=dict(losses=int(s>.125),pairs=i,exact=i*2,loss=1.))
                  for i,s in enumerate(train.base.old.SCALES)]
        self.assertEqual(.125,train.best(trials)["scale"])
        with self.assertRaises(ValueError):
            train.best(trials[:-1])

    def test_training_files_frozen(self):
        spec = json.loads(prepare.PIN.read_text())
        for name,sha in spec["identity"].items():
            if not name.startswith("local/"):
                self.assertEqual(sha,prepare.digest(prepare.old.ROOT/name),name)
        self.assertEqual(24,len(list(diagnostics.examples())))


class Routing(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()
        self.offer = selector.Offer("There were 3 trays with 8 rolls each. What was the total?",
                                    "24","compute",3.,(3,8))

    def test_expression_limits_and_operand_protection(self):
        self.assertEqual(16,arithmetic.execute((7,3,4),[0,1,"-",2,"*"]))
        for program in ([1,1,"+"],[2,0,"+"],[0,1,"//"],[1,0,"-"],[0,1,"eval"],[0,1,True]):
            with self.assertRaises(ValueError):
                arithmetic.execute((9,4),program)
        with self.assertRaises(ValueError):
            arithmetic.execute((9999,9998),[0,1,"*"])
        self.assertTrue({3,5,8,11,24}.issubset(arithmetic.plausible((3,8))))
        self.assertIn(16,arithmetic.plausible((7,3,4)))

    def test_answer_can_equal_one_of_the_inputs(self):
        info = features.describe("Mia has 8 pens. Jo has 4 pens.","How many more pens does Mia have?")
        self.assertIn(4,[v for v,_ in features.programs_for((8,4),info,[])])

    def test_no_silent_loss_of_source_quantities(self):
        for quantity in ("two",".5","３","-3","1,000","$5","20%","3/4","2 × 3"):
            text = f"A shop had 16 oranges, sold 5 and donated {quantity}. How many remain?"
            self.assertIsNone(selector.numeric_parts(text),quantity)
        for query in ("What color were the lids?","Were the lids blue?"):
            self.assertIsNone(selector.numeric_parts("The total was 12, including 5 blue lids. "+query))

    def test_guarded_correction_spends_both_budgets(self):
        cost = len(self.tok.encode("24"))+1
        for answer,stop,route in (("3",True,"fallback"),("5",True,"fallback"),("24",True,"fallback"),
                                  ("unknown",True,"fallback"),("16",True,"program"),("16",False,"fallback")):
            before = answer,stop,8,route
            self.assertEqual(before,selector.apply(self.tok,before,self.offer,384))
        before = ("16",True,8,"fallback")
        self.assertEqual(before,selector.apply(self.tok,before,self.offer,384,strict=True))
        self.assertEqual(before,selector.apply(self.tok,before,self.offer,7+cost))
        self.assertEqual(("24",True,8+cost,"compute"),selector.apply(self.tok,before,self.offer,8+cost))

    def test_all_layouts_exclude_formatting_spans(self):
        body,question = "Mara kept the keys near the window.","Who kept the keys?"
        for i in range(16):
            text = prepare.combine(body,question,prepare.LITERAL[i//4],i)
            with patch.object(features,"spans",return_value=[]) as generate:
                selector.predict({"language":{}},text)
                generate.assert_called_once_with(body,question[:-1])

    def test_no_transforms_or_nested_requests(self):
        for cue in ("Reply with one word.","Write JSON.","Explain each step.","Use uppercase."):
            self.assertIsNone(selector.predict({},"Jon met Ada before lunch. Who met Ada? "+cue))
        with self.assertRaises(ValueError):
            worker.run([dict(id=1,prompt="request",expected="hidden")],"candidate")

    def test_changed_preview_refused(self):
        with patch.object(runtime,"identity",return_value={}):
            with self.assertRaisesRegex(ValueError,"Changed"):
                runtime.verify()

    def test_literal_followup_only_changes_invalid_fallback_spans(self):
        text = "Copy the exact name. May left before Lucas. Who left first?"
        proposal = selector.Offer(text,"May","language",3.)
        for previous,route in (("Lucas","fallback"),("unknown","fallback"),("31","grounded")):
            prior = (previous,True,3,route)
            self.assertEqual(prior,literal.Decoder.apply(self.tok,prior,proposal,384))
        for previous in ("31","","Luc"):
            prior = (previous,True,3,"fallback")
            expected = 3+len(self.tok.encode("May"))+1
            self.assertEqual(("May",True,expected,"literal"),
                             literal.Decoder.apply(self.tok,prior,proposal,expected))
            self.assertEqual(prior,literal.Decoder.apply(self.tok,prior,proposal,expected-1))
            self.assertEqual(prior,literal.Decoder.apply(self.tok,prior,proposal,384,strict=True))
        self.assertFalse(literal.supported("Maybe later","May"))

    def test_literal_followup_does_not_change_quantity_decisions(self):
        prior = ("16",True,3,"fallback")
        self.assertEqual(selector.apply(self.tok,prior,self.offer,32),
                         literal.Decoder.apply(self.tok,prior,self.offer,32))
        text = "Dina left before Ray. Who left first?"
        choice = selector.Offer(text,"Dina","language",1.)
        self.assertEqual(prior,literal.Decoder.apply(self.tok,prior,choice,32))

    def test_retains_abstentions_normalized_phrases_and_counts(self):
        for previous in ("Unknown.","None.","New York","Ｎｅｗ Ｙｏｒｋ"):
            prior = (previous,True,3,"fallback")
            text = "Copy the exact answer. Sam visited New  York and Rome. Where did Sam go first?"
            offer = selector.Offer(text,"Rome","language",1.)
            self.assertEqual(prior,reading.Decoder.apply(self.tok,prior,offer,32))
        for text in ("Mira held a copy. Theo held a copy. How many people held a copy?",
                     "Copy the answer. Mira and Theo won. How many people won?"):
            offer = selector.Offer(text,"Mira","language",1.)
            prior = ("2",True,2,"fallback")
            self.assertEqual(prior,reading.Decoder.apply(self.tok,prior,offer,32))
        text = "Copy the exact name. Mira won by a mile. Who won?"
        offer = selector.Offer(text,"Mira","language",1.)
        self.assertEqual("Mira",reading.Decoder.apply(self.tok,prior,offer,32)[0])


class Grading(unittest.TestCase):
    def test_confirmation_cannot_change_sections_or_target_type(self):
        rows = [dict(section="mixed" if i<60 else "language",
                     expected="unknown" if i>=96 else "5") for i in range(100)]
        for k,v in (("section","language"),("expected","three")):
            with self.assertRaisesRegex(ValueError,"sections or labels"):
                assessment.exposure(dict(confirm=[dict(rows[0],**{k:v}),*rows[1:]]))

    def test_broken_pairs_and_crossed_losses(self):
        def item(i,pair):
            arms = {k:dict(id=i,suite="instruction",passed=(i%2==int(k==worker.KEY)))
                    for k in assessment.MODELS}
            return dict(pair=pair),arms
        out = assessment.report([item(0,"a"),item(1,"a")],paired=True)
        self.assertEqual(1,out["integrated"]["losses"])
        self.assertEqual(1,out["integrated"]["gains"])
        self.assertEqual(0,out["complete"][worker.KEY])
        self.assertEqual(0,out["integrated"]["unit_gains"])
        with self.assertRaises(ValueError):
            assessment.report([item(0,"a"),item(1,"b")],paired=True)

    def test_changed_blind_or_code_cases_cannot_pass_without_evidence(self):
        log = retention.change_log()
        for c in (dict(id=4,previous="before"),dict(id=2,kind="program")):
            retention.update(log,"extra",c,dict(answer="before"),dict(answer="after"))
        self.assertEqual(2,log["pending"])
        self.assertEqual(0,log["gains"])


if __name__=="__main__":
    unittest.main()
