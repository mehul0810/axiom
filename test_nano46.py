import unittest
from model.nano46.fit import encode,learning,p
from model.nano46.diagnose import tokenize
from evals.nano46_retention import transitions


class Matched(unittest.TestCase):
    def test_pair(self):
        pairs = [("above"," 9"),("below"," -9")]
        rows,order = encode(pairs)
        tok = p.Tokenizer()
        self.assertEqual([tok.decode(r[list(r).index(p.ASSISTANT)+1:-1]) for r in rows],
                         [" 9"," -9"," -9"," 9"])
        for width,indices in order:
            ids,w,_,_ = learning.batch(rows,width,[j for i in indices for j in (2*i,2*i+1)])
            for x,mask in zip(ids,w>1):
                self.assertEqual(list(mask).index(True),list(x).index(p.ASSISTANT))

    def test_sign(self):
        lengths = tokenize(p.Tokenizer())
        self.assertEqual(lengths["negative"],{"2":20})
        self.assertEqual(lengths["small"],{"1":21})

    def test_changes(self):
        result = transitions(["Explain an integer","Give one integer only."],[True,False],[False,True])
        self.assertEqual(result["direct"]["lost"],[0])
        self.assertEqual(result["routed"]["lost"],[])
        self.assertEqual(result["routed"]["gains"],1)
