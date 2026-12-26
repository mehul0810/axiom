"""Use synthetic requests to check the no-loss decision and post-trial budget."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from evals import nano24
from model.nano import __main__ as nano
from model.nano24 import preserved as policy


class PolicyTests(unittest.TestCase):
    def test_both_forms_of_retention_bind(self):
        g = nano24.grades
        totals = {g.BASE:0,g.KEY:2,g.OLD_RAW:0,g.RAW:2,g.QWEN:2}
        rows = {k:dict(total=n,counts=totals,complete=totals,vs_parent=dict(gains=1,losses=0))
                for k,n in g.SIZES.items()}
        previous = dict(total=5098,pending=0,gains=0,losses=0,raw=dict(earlier=dict(losses=0)))
        def passes():
            return nano24.decision(rows,previous,dict(public={}))["eligible_for_confirmation"]
        self.assertTrue(passes())
        for item,key in ((previous["raw"]["earlier"],"losses"), (previous,"pending"),
                         (rows["code"]["vs_parent"],"losses"),(previous,"losses")):
            item[key] = 1
            self.assertFalse(passes())
            item[key] = 0

    def test_stopped_grounded_or_protected_answers(self):
        text = "The delivery from Mia arrived in Lincoln on Sunday. Who sent it? Name only."
        for draft in (("Mia",True,2,"fallback"),("mia.",True,3,"fallback"),
                      ("Sam",True,2,"instruction"),("Sue",False,3,"fallback"),
                      ("33",True,2,"fallback"),("yes",True,2,"fallback")):
            self.assertTrue(policy.protect(text,draft))
        self.assertFalse(policy.protect(text,("Ada",True,2,"fallback")))
        for q in ("How many deliveries arrived? Respond only with a number.",
                  "Write a Python program. Which answer should be printed? Give only a number.",
                  "Who arrived first? Who arrived second? Answer only with the two names."):
            self.assertIsNone(policy.question(q))

    def test_replacement_fits_in_remaining_budget(self):
        from types import SimpleNamespace
        tok = nano.Tokenizer()
        text = "The delivery from Mia arrived in Lincoln on Sunday. Who sent it? Name only."
        ids = nano.prompt_ids(tok,text,384)
        size = len(tok.encode("Mia"))+1
        draft = ("Ada",True,3,"fallback")
        net = policy.Decoder(SimpleNamespace(parent=None))
        with patch.object(policy.runtime.previous,"generate_counted",return_value=draft) as parent, \
                patch.object(policy,"rank",return_value="Mia"):
            self.assertEqual(net.generate(None,tok,ids,size+2),draft)
            self.assertEqual(net.generate(None,tok,ids,size+3),("Mia",True,size+3,"grounded"))
            self.assertEqual(parent.call_count,2)

    def test_match_uses_source_only(self):
        text = "The postman left a bag at the station. Where did he leave it? Answer only."
        values = {a for _,_,_,a in policy.candidates(text,policy.question(text),nano.Tokenizer())}
        self.assertIn("station",values)
        self.assertNotIn("Where",values)
        self.assertNotIn("Answer",values)
