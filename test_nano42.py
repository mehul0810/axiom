import unittest
from itertools import islice
from model.nano42.data import correct,examples
from model.nano42.runtime import requested,Decoder
from model.nano.tokenizer import Tokenizer,BOS,USER,ASSISTANT
import numpy as np


class Calls(unittest.TestCase):
    def test_binding(self):
        values = dict(x=1,y=2)
        self.assertTrue(correct("m.f(y=2,x=1)","m.f",values))
        for bad in ("m.f(x=True,y=2)","m.f(x=1,x=1,y=2)","m.f(x=1,y=3)",
                    "m.f(x=1,y=2);f()","m.f(1,2)","f(x=1,y=2)","m.f(x=f(),y=2)"):
            self.assertFalse(correct(bad,"m.f",values))

    def test_scope(self):
        for text in ("Explain a Python call to f(x: int)", "Call f(x: str) in Python",
                     "Do not call f(x: int) in Python","Define a Python function f(x: int)",
                     "Call f(x: int, y: str) in Python","Call f(x) in Python"):
            self.assertFalse(requested(text))
        for q,a,name,v in islice(examples(True),64):
            self.assertEqual(requested(q),": int" in q)
            self.assertTrue(correct(a,name,v))

    def test_cached_route(self):
        class Stub:
            tok = Tokenizer()

            def __call__(self,x,state,only_last):
                return self,42
        net = Decoder(Stub(),Stub())
        for text,expected in (("Call f(x: int) in Python",net.adapted),("Hello",net.net)):
            ids = [BOS,USER,*net.tok.encode(text),ASSISTANT]
            model,cache = net(np.array([ids]))
            self.assertIs(model,expected)
            self.assertIs(net(np.array([[33]]),cache)[0],expected)
