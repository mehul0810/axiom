import unittest
from evals.nano45 import summarize
from evals.nano45_retention import arms,changes
from model.nano45.select import explicit
from model.nano45.runtime import numeric


class Language(unittest.TestCase):
    def test_routing(self):
        for prompt in ("Explain an integer", "Give a Python function returning an integer.",
                       "Return a list of integer values.", "Implement an integer array."):
            self.assertTrue(numeric(prompt))
            self.assertFalse(explicit(prompt))
        self.assertTrue(explicit("Answer with a signed integer only."))
        self.assertFalse(numeric("Give a Python call for f(x: int) using an integer."))

    def test_no_partial_credit(self):
        rows = [dict(expected=s) for s in ("2","-2","UNKNOWN","4")]
        scores = summarize(rows,[" 2","2","UNKNOWN","4."])
        self.assertEqual((scores["correct"],scores["paired"],scores["abstentions"]),(2,0,1))

    def test_losses_not_offset_by_gains(self):
        texts = ["Explain an integer","Answer with an integer only."]
        result = changes(arms(texts,[True,False],[False,True]))
        self.assertEqual(result["direct"]["lost"],[0])
        self.assertEqual(result["routed"]["lost"],[0])
        self.assertEqual(result["explicit"]["lost"],[])
