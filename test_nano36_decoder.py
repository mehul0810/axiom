"""Exercise the neural decoder's refusal and selection boundaries without Metal."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from model.nano36 import decoder, features as f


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

    def test_preserve_when_parent_confident_or_read_uncertain(self):
        question = "The van is blue and the bus is red. What color is the van?"
        self.assertEqual(self.predict(question,f.READ),"blue")
        self.assertIsNone(self.predict(question,f.READ,trusted="re"))
        self.assertIsNone(self.predict(question,f.READ,uncertain=True))
        self.assertIsNone(self.predict(question,f.KEEP))

    def test_python_requires_named_function_and_compatible_fields(self):
        prompt = "Write process(values) in Python."
        self.assertIn("n % 3 != 0", self.predict(prompt,f.PROGRAM))
        self.assertIsNone(self.predict(prompt,f.PROGRAM,uncertain=True))
        self.assertIsNone(self.predict("Write an integer transform?",f.PROGRAM))
        self.assertIsNone(self.predict(prompt,f.PROGRAM,slots=("filter","3","add","double","sum")))
        self.assertIsNone(self.predict(prompt,f.PROGRAM,slots=("filter","3","exclude","exit()","sum")))
