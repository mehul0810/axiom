"""Synthetic follow-up boundary and evidence tests. No answers or weights required."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
missing = None
try:
    from evals import nano28 as trial,nano28_audit as audit
    from model.nano28 import bounded,numeric,prepare,preview
except ModuleNotFoundError as exc:
    if exc.name not in ("numpy","tokenizers"):
        raise
    missing = exc.name


@unittest.skipIf(missing,f"Nano checks need {missing}")
class FollowUp(unittest.TestCase):
    question = "Tess has 7 keys and Manu has 4 keys. How many keys do they have together? "

    def test_format_boundaries(self):
        for suffix in (*prepare.DIGITS,"Return one number only.","Provide the integer alone."):
            self.assertEqual((7,4),bounded.eligible(self.question+suffix)[2])
            self.assertFalse(preview.conflicts(self.question+suffix))
        model = preview.Decoder(None,{})
        with patch.object(bounded.Decoder,"propose",return_value=object()):
            for conflict in ("Do not use digits.","Write both numbers.","Include the item name."):
                self.assertIsNone(model.propose(self.question+"Digits only. "+conflict))
        for conflict in ("Use units.","Include the unit.","Explain.","Give reasons.",
                         "Use Roman numerals.","Give a sentence."):
            self.assertIsNone(bounded.eligible(self.question+"Digits only. "+conflict))
        for invalid in ("Please write a number with units.","Return the number and explain.",
                        "Answer with a number.","Give your opinion."):
            self.assertIsNone(bounded.eligible(self.question+invalid))

    def test_preserve_all_integers_and_charge_every_token(self):
        tok = trial.nano.Tokenizer()
        offer = numeric.Proposal("11",(7,4),"calculate")
        cost = 19+len(tok.encode("11"))+1
        fence = chr(96)*3
        for text in ("def count():\n    return 1 + 1","missing",
                     fence+"python\ndef f():\n    return 1\n"+fence):
            before = text,True,19,"fallback"
            self.assertEqual(before,preview.Decoder.apply(tok,before,offer,cost-1))
            self.assertEqual(("11",True,cost,"calculate"),preview.Decoder.apply(tok,before,offer,cost))
        for text in ("61","3","7","11","28","-7 units","7.4","7 + 4 = 11","-1","003","1/4"):
            for value in (text,fence+"\n"+text+"\n"+fence):
                before = value,True,19,"fallback"
                self.assertEqual(before,preview.Decoder.apply(tok,before,offer,384))
        for route in ("tool","program","literal","compute"):
            before = "61",True,10,route
            self.assertEqual(before,preview.Decoder.apply(tok,before,offer,384))
        before = "61",False,19,"fallback"
        self.assertEqual(before,preview.Decoder.apply(tok,before,offer,384))

    def test_malformed_archive_and_unresolved_changes_block_replay(self):
        original = dict(id="demo",prompt_tokens=23,generation_tokens=3,finish_reason="stop",
                        answer="62",route="fallback")
        audit.validate(dict(index=0,before=original))
        for key,value in (("answer",None),("route",None),("route"," "),("prompt_tokens",True),
                          ("generation_tokens",False),("extra",0),("finish_reason","unknown")):
            with self.assertRaises(ValueError):
                audit.validate(dict(index=0,before=dict(original,**{key:value})))
        with patch.object(audit.retention,"replay",return_value={"history":dict(proposals=1,matched=0)}):
            with self.assertRaisesRegex(ValueError,"Unresolved"):
                audit.replay(None,[],[],{})

    def test_corrupt_losses(self):
        valid = dict(lengths=[12,10],before=[21.,16.],after=[18.,15.])
        audit.losses(valid)
        for key,values in (("lengths",[-1,23]),("lengths",[1,384]),("before",[True,True]),
                           ("after",[1e308,1e308]),("after",[float("nan"),5.]),("before",[8.])):
            with self.assertRaises(ValueError):
                audit.losses(dict(valid,**{key:values}))

    def test_counts_are_passage_paired(self):
        cases = [dict(id=str(i),pair=str(i//2)) for i in range(4)]
        rows = {k:[dict(id=c["id"],suite="instruction",passed=(k==trial.KEY or i==0))
                   for i,c in enumerate(cases)] for k in trial.MODELS}
        report = trial.compare(cases,rows,True)
        self.assertEqual((3,2),(report["integrated"]["gains"],report["integrated"]["paired"]["gains"]))
        cases[1]["pair"],cases[2]["pair"]=cases[2]["pair"],cases[1]["pair"]
        with self.assertRaises(ValueError):
            trial.compare(cases,rows,True)

    def test_restoring_a_prior_error_reports_the_dropped_success(self):
        from evals import nano28_preview
        case = dict(id="synthetic",prompt=self.question+"Digits only.",suite="instruction",
                    expected="11",form="literal")
        ids = trial.nano.prompt_ids(trial.nano.Tokenizer(),case["prompt"],384)
        before = dict(id=case["id"],prompt_tokens=len(ids),generation_tokens=3,finish_reason="stop",
                      answer="89",route="fallback")
        choice = numeric.Proposal("11",(7,4),"calculate")
        with patch.object(bounded.Decoder,"propose",return_value=choice):
            counts,outputs = nano28_preview.replay([case],{0:before},bounded.Decoder(None,{}),
                                                   preview.Decoder(None,{}))
        self.assertEqual(before,outputs[0])
        self.assertEqual(0,counts["changed"])
        self.assertEqual(1,counts["vs_bounded"]["losses"])
