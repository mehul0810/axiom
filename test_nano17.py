"""CPU checks for evidence binding, rehearsal, package and comparison integrity."""
from collections import Counter
import json
from pathlib import Path
from random import Random
import unittest
from unittest.mock import patch

from model.nano11.sources import digest
from model.nano14.batches import targets
from model.nano14.digits import STATES
from model.nano17 import events,polar,practice,runtime,train


class EventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = [[-1,0] for _ in range(STATES)]
        for x in range(130):
            for y in range(13):
                for op in ("+","-"):
                    if op=="-" and x<y:
                        continue
                    for i,d,c in targets([x,y],[op])[1]:
                        cls.table[i] = [d,c]

    def test_verified_update_does_not_learn_adverbs(self):
        rng = Random(1770)
        groups = [practice.render(pair,rng) for pair in practice.PAIRS]
        weights = {}
        train.update(weights,groups,self.table)
        self.assertFalse(set(practice.ADVERBS).intersection(weights))
        for group in groups:
            for q,_,answer in group:
                self.assertEqual(events.predict(weights,q,self.table),answer)
        self.assertIsNone(events.predict(weights,
            "Kim has 12 coins. She immediately misplaces 4 coins. How many coins remain?",self.table))
        q,labels,a = groups[0][0]
        for prompt,steps,answer in ((q,labels,"0"),(q,["start","-",labels[-1]],a),
                                    (q.replace("tokens","unlisted") if "tokens" in q else "bad",labels,a)):
            with self.assertRaises(ValueError):
                practice.verify(prompt,steps,answer)
        with self.assertRaises(ValueError):
            practice.verify("Bea has 12 tokens. Bea soon gives 4 tokens to Bea. "
                            "Bea buys 2 tokens. How many tokens does Bea have now?",["start","-","+"],"10")

    def test_grounding(self):
        weights = dict(gives=-1,sends=-1,buys=1,sells=-1)
        def read(text):
            return events.predict(weights,text,self.table)
        prefix = "Give just the number. Kim has 12 coins. "
        ask = " How many coins does Kim have now?"
        self.assertEqual(read(prefix+"She buys 4 coins and sells 3 coins."+ask),"13")
        self.assertEqual(read(prefix+"Sam gives her 4 coins and sends her 3 coins."+ask),"19")
        for tail in ("She sells 4 coins. How many coins did Kim sell?",
                     "She buys 4 apples."+ask, "She buys 4 out of 5 coins."+ask,
                     "She buys 4 coins. How many coins does Joe have now?",
                     "She buys 4 coins."+ask+" Then she loses 3.",
                     "She buys 4 coins. How many apples does Kim have?",
                     "She sells 4 coins and loses the rest."+ask):
            with self.subTest(tail=tail):
                self.assertIsNone(read(prefix+tail))

    def test_earlier_actions_win(self):
        reader = object.__new__(runtime.Actions)
        reader.weights = {"fixed":{"buys":1.}}
        from unittest.mock import Mock
        reader.previous = Mock()
        reader.previous.actions.table = self.table
        text = "Kim has 12 coins. She buys 4 coins. How many remain?"
        reader.previous.span.return_value = "frozen"
        self.assertIsNone(reader.propose(text,"fixed"))
        reader.previous.span.return_value = None
        self.assertEqual(reader.propose(text,"fixed"),"16")


class InferenceTests(unittest.TestCase):
    def test_polar_proofs(self):
        weights = {"taller":["height/high",30,30],"shorter":["height/low",30,30]}
        def answer(q):
            return polar.predict(weights,"Answer yes or no. "+q)
        self.assertEqual(answer("Kim is taller than Sam. Sam is taller than Joe. Is Joe shorter than Kim?"),"yes")
        self.assertEqual(answer("All larks are birds. No birds are mammals. Pat is a lark. Is Pat a mammal?"),"no")
        for q in ("Kim is taller than Sam. Sam is taller than Kim. Is Kim taller than Sam?",
                  "Kim isn't taller than Sam. Is Kim taller than Sam?", "Kim will swim. Did Kim swim?",
                  "Kim was taller than Sam. Is Kim taller than Sam?", "Kim is cold. Is Kim happy?",
                  "Kim is cold. Kim is not cold. Is Kim cold?"):
            with self.subTest(q=q):
                self.assertIsNone(answer(q))

    def test_frozen_packet_and_budgets(self):
        from evals import blind17
        rows = blind17.cases()
        self.assertEqual(Counter(q["suite"] for q in rows),dict.fromkeys(blind17.SUITES,40))
        self.assertEqual(len({q["prompt"] for q in rows}),160)
        self.assertEqual(len({q["id"] for q in rows}),160)
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            self.assertEqual(a["suite"],b["suite"])
            self.assertNotEqual(a["expected"],b["expected"])
        data = json.loads(runtime.PIN.read_text())
        self.assertEqual(data["exclusion_packet"],blind17.SHA256)
        self.assertEqual(data["worker"],digest(Path("evals/nano17_worker.py")))
        for name,value in data["data_sources"].items():
            self.assertEqual(digest(runtime.HERE/name),value)
        self.assertEqual(tuple(r["seed"] for r in data["events"]["seeds"]),train.SEEDS)
        for run in data["events"]["seeds"]:
            self.assertEqual(len(run["rounds"]),train.ROUNDS)
            for row in run["rounds"]:
                for policy in train.POLICIES:
                    selected = row[policy]["selected"]
                    self.assertEqual(len(set(selected)),train.BUDGET)
                    self.assertEqual(len(selected),train.BUDGET)
        self.assertEqual(data["selected"],max(runtime.MODES,key=data["events"]["scores"].get))
        if runtime.EXPORT.is_dir():
            runtime.verify()
            with patch.object(runtime,"identity",return_value={}):
                with self.assertRaises(ValueError):
                    runtime.verify()


if __name__=="__main__":
    unittest.main()
