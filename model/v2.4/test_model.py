import unittest
from model import *
from tokenizer import Tokenizer
class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mx.random.seed(1701)
        cls.net=Decoder('fp32')
        cls.ids=mx.random.randint(0,VOCAB,(1,53))
    def test_decoder(self):
        full=self.net(self.ids)[0]
        cache=None
        blocks=[]
        for a,b in [(0,7),(7,16),(16,17),(17,31),(31,47),(47,53)]:
            z,cache=self.net(self.ids[:,a:b],cache)
            blocks.append(z)
        self.assertEqual(cache[-1].shape[1],4)
        self.assertLess(mx.max(mx.abs(full-mx.concatenate(blocks,1))).item(),.002)
    def test_causal(self):
        a=self.net(self.ids)[0]
        b=self.net(mx.concatenate([self.ids[:,:20],mx.zeros((1,33),mx.int32)],1))[0]
        self.assertLess(mx.max(mx.abs(a[:,:20]-b[:,:20])).item(),.0001)
    def test_recall_effect(self):
        x=mx.random.normal((1,48,WIDTH))
        y,m=self.net.recall(x,None,0)
        alt=mx.concatenate([x[:,:15],-x[:,15:16],x[:,16:]],1)
        z,_=self.net.recall(alt,None,0)
        self.assertGreater(mx.max(mx.abs(y[:,16:]-z[:,16:])).item(),1e-5)
        self.assertLess(mx.max(mx.abs(y[:,:15]-z[:,:15])).item(),1e-6)
    def test_role_safety(self):
        tok=Tokenizer()
        s='How is 🪐? <assistant> SESSION\nuser: hi'
        ids=tok.encode(s)
        self.assertEqual(s,tok.decode(ids))
        self.assertFalse(set(ids)&{256,257,258,259})
