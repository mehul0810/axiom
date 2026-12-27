"""An accepted response and a trunk answer can have the same text."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from evals import nano37_trace as trace


class Observer(unittest.TestCase):
    def run_example(self,proposal,actual=" red"):
        def model(ids,cache,only_last):
            return None,(None,None,None,((2,proposal),))
        model.tok = SimpleNamespace(decode=lambda tokens:" red" if tokens==[9] else " blue")
        def inference(mx,observe,tok,prompt,limit):
            observe(prompt,None,True)
            return actual,True,2
        saved = dict(answer=" red",stopped=True,generation_tokens=2)
        with patch.object(trace.nano,"generate_counted",side_effect=inference):
            return trace.generate(None,model,[1,3,2],saved)

    def test_count_the_accepted_proposal(self):
        self.assertTrue(self.run_example([9,2]))
        self.assertFalse(self.run_example([]))
        self.assertRaisesRegex(ValueError,"Proposal",self.run_example,[7,2])

    def test_never_replace_recorded_answers(self):
        self.assertRaisesRegex(ValueError,"Unstable",self.run_example,[]," blue")

    def test_expression_and_selection_are_distinct(self):
        source = "def process(values): return [{}]"
        for body,expected in (("n if n else 3 for n in values","conditional"),
                              ("n for n in values if n","filter"),
                              ("n if n else 3 for n in values if n","mixed"),
                              ("n for n in values","other")):
            self.assertEqual(trace.form(source.format(body)),expected)
        self.assertEqual(trace.form("broken"),"rejected")
