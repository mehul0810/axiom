"""Exercise the neural decoder's refusal and selection boundaries without Metal."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from model.nano37 import decoder, features as f


def softmax(x):
    weights = np.exp(x-np.max(x))
    return weights/weights.sum()


class ControlledOutput(unittest.TestCase):
    def predict(self, q, mode, *, trusted="", word="blue", uncertain=False, slots=None):
        labels = slots or ("filter","3","exclude","double","reverse")
        spec = dict(vocab={},slots=[[k,"other"] for k in labels])
        def scores(ids,shape):
            route = np.zeros((1,4))
            route[0,mode] = 12.
            span = np.zeros(ids.shape)
            raw = f.prior.WORDS.findall(q)
            if word in raw:
                span[0,raw.index(word)+1] = 12.
            logits = [np.array([[10.,0.]]) for _ in labels]
            if uncertain:
                logits[2] = np.array([[0.,0.]])
                span[:] = 0.
            return route,span,logits
        net = decoder.Decoder(None, SimpleNamespace(scores=scores), spec)
        mx = SimpleNamespace(softmax=softmax,array=np.asarray)
        with patch.dict(sys.modules,{"mlx":SimpleNamespace(core=mx),"mlx.core":mx}):
            proposal = net.predict(tuple(net.tok.encode(q)), trusted)
        if not proposal:
            return None
        self.assertEqual(proposal[-1],decoder.EOS)
        return net.tok.decode(proposal[:-1]).strip()

    def test_unknown_requires_explicit_request(self):
        question = "How tall is the tree?"
        self.assertIsNone(self.predict(question,f.UNKNOWN))
        self.assertEqual(self.predict(question+" Say unknown when unsure.",f.UNKNOWN),"unknown")
        self.assertIsNone(self.predict("This is unknown.",f.UNKNOWN))

    def test_prefix_cannot_block_evidence_but_uncertainty_can(self):
        question = "The van is blue and the bus is red. What color is the van?"
        self.assertEqual(self.predict(question,f.READ),"blue")
        self.assertEqual(self.predict(question,f.READ,trusted="re"),"blue")
        self.assertIsNone(self.predict(question,f.READ,uncertain=True))
        self.assertIsNone(self.predict(question,f.KEEP))

    def test_python_requires_named_function_and_compatible_fields(self):
        prompt = "Write process(values) in Python."
        self.assertIn("n % 3 != 0", self.predict(prompt,f.PROGRAM))
        self.assertIsNone(self.predict(prompt,f.PROGRAM,uncertain=True))
        self.assertIsNone(self.predict("Write an integer transform?",f.PROGRAM))
        self.assertIsNone(self.predict(prompt,f.PROGRAM,slots=("filter","3","add","double","sum")))
        self.assertIsNone(self.predict(prompt,f.PROGRAM,slots=("filter","3","exclude","exit()","sum")))

    def test_scale_one_and_conditional_are_distinct_from_filter(self):
        q = "Write process(values) in Python."
        change = self.predict(q,f.PROGRAM,slots=("conditional","3","include","double","forward"))
        self.assertIn("else",change)
        self.assertNotIn("else",self.predict(q,f.PROGRAM))
        shift = self.predict(q,f.PROGRAM,slots=("affine","1","add","3","forward"))
        self.assertIn("+ 3",shift)
        self.assertNotIn("%",shift)
        self.assertIsNone(self.predict(q,f.KEEP))

    def test_no_copy_for_punctuation_or_ineligible_slot(self):
        self.assertIsNone(self.predict("Where is blue?",f.READ))
        self.assertIsNone(self.predict("Find the blue car.",f.READ))

    def test_process_as_a_noun_does_not_block_reading(self):
        q = "The mixing process uses clay. What material is used?"
        self.assertEqual(self.predict(q,f.READ,word="clay"),"clay")
        self.assertEqual(self.predict(q+" Reply unknown for missing facts.",f.UNKNOWN),"unknown")
        self.assertIsNone(self.predict("Where is the mill?",f.PROGRAM))
