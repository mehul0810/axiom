"""Check rendered stories independently of the original role assignments."""
from collections import Counter, defaultdict
import re
import unittest

from model.nano.tokenizer import Tokenizer
from model.nano33 import narratives


class TestNarratives(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = narratives.training()
        cls.dev = narratives.development()

    def test_disjoint_content_and_questions(self):
        self.assertEqual((len(self.train),len(self.dev)),(4608,192))
        self.assertEqual(self.train,narratives.training())
        self.assertEqual(self.dev,narratives.development())
        normalized = lambda s: " ".join(re.findall("[a-z]+",s.lower()))
        a,b = self.train,self.dev
        self.assertFalse({normalized(p) for p,*_ in a} & {normalized(p) for p,*_ in b})
        self.assertFalse({normalized(q) for _,q,*_ in a} & {normalized(q) for _,q,*_ in b})
        self.assertEqual(len({(normalized(p),normalized(q)) for p,q,_,_ in a+b}),4800)

    def test_position_balance_and_contrasts(self):
        for rows,scenes in ((self.train,narratives._TRAIN),(self.dev,narratives._DEVELOPMENT)):
            buckets = defaultdict(Counter)
            contrast = Counter()
            for left,right in zip(rows[::2],rows[1::2],strict=True):
                p,q,a,b = left
                other,s,c,d = right
                self.assertEqual((a,b),(d,c))
                self.assertNotEqual(a,b)
                self.assertNotEqual(p==other,q==s)
                if q==s:
                    swapped = re.sub(r"\b("+a+"|"+b+r")\b",lambda m:b if m[0]==a else a,p)
                    self.assertEqual(swapped,other)
                scene, = [domain for domain in scenes if p.startswith(domain.lead)]
                words = set(scene.candidates.split())
                for member,(text,query,answer,foil) in enumerate((left,right)):
                    mentions = [word for word in re.findall("[A-Za-z]+",text) if word in words]
                    self.assertEqual(len(mentions),4)
                    self.assertEqual(len(set(mentions)),4)
                    self.assertIn(foil,mentions)
                    self.assertFalse(set(re.findall("[A-Za-z]+",query)) & words)
                    self.assertTrue(query.endswith("?"))
                    buckets[scene.lead,q==s,query,member][mentions.index(answer)] += 1
                contrast[scene.lead,q==s] += 1
            self.assertEqual(len(contrast),2*len(scenes))
            self.assertEqual(len(set(contrast.values())),1)
            for group,counts in buckets.items():
                self.assertEqual(set(counts),set(range(4)),group)
                self.assertEqual(len(set(counts.values())),1,group)

    def test_unique_token_spans_for_answer_and_foil(self):
        tok = Tokenizer()
        for p,q,a,b in self.train+self.dev:
            prompt = tok.encode(p+" "+q)
            for word in (a,b):
                target = tok.encode(" "+word)
                self.assertEqual(tok.decode(target)," "+word)
                starts = [i for i in range(len(prompt)) if prompt[i:i+len(target)]==target]
                self.assertEqual(len(starts),1,(p,q,word))

    def test_rendered_evidence_supports_question(self):
        # Rebuild a reverse index from intact phrases. Even when two statements
        # are joined, one complete fact must support the question's answer.
        scenes = narratives._TRAIN+narratives._DEVELOPMENT
        queries = {q:(scene,role) for scene in scenes for role in scene.roles for q in role[3:]}
        self.assertEqual(len(queries),8*len(scenes))
        for passage,question,answer,foil in self.train+self.dev:
            scene,role = queries[question]
            content = passage.removeprefix(scene.lead).lower()
            for candidate,expected in ((answer,1),(foil,0)):
                hits = sum(fmt.format(x=candidate).lower()[:-1] in content for fmt in role[1:3])
                self.assertEqual(hits,expected,(passage,question,candidate))

    def test_ambiguous_and_missing_bindings_rejected(self):
        scene = narratives._TRAIN[0]
        names = scene.candidates.split()[:4]
        facts = [r[1].format(x=x) for r,x in zip(scene.roles,names,strict=True)]
        for corrupted in (facts[:-1],facts+[facts[-1]],facts[:-1]+[facts[-1]+" "+names[0]],
                          facts[:-1]+[facts[0].replace(names[0],names[-1])]):
            with self.assertRaises(ValueError):
                narratives._read(scene,corrupted,names)
