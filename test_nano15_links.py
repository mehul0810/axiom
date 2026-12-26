"""Check both rendered evidence and first-token supervision without a model."""
from itertools import islice
import unittest

from model.nano12.spans import LIMIT, WORD
from model.nano15 import links


class LinkTest(unittest.TestCase):
    def test_seed_and_counterfactuals(self):
        for kind in ("order","state","reading"):
            with self.subTest(kind=kind):
                first = list(islice(links.groups(kind,50),10))
                self.assertEqual(first,list(islice(links.groups(kind,50),10)))
                self.assertNotEqual(first,list(islice(links.groups(kind,51),10)))
                seen = set()
                for a,b in islice(links.groups(kind,132),512):
                    self.assertNotEqual(a[1],b[1])
                    fa,qa = links._split(a[0])
                    fb,qb = links._split(b[0])
                    self.assertEqual(fa,fb)
                    self.assertNotEqual(qa,qb)
                    # A compound comparison has two edges in a single fact.
                    # Two inventories and a swap make the shortest state chain.
                    edges = sum(1+fact.count(" but ") for fact in fa)
                    self.assertGreaterEqual(edges,dict(order=2,state=3,reading=4)[kind])
                    for text,answer,index in (a,b):
                        words = WORD.findall(text)
                        self.assertLessEqual(len(words),LIMIT)
                        self.assertFalse(any(c.isdigit() for c in text))
                        self.assertTrue(answer.isalpha())
                        self.assertEqual(index,words.index(answer))
                        self.assertEqual(answer,links.solve(kind,text))
                        self.assertNotIn(text,seen)
                        seen.add(text)

    def test_transitivity_with_both_directions(self):
        facts = "Lina is taller than Maya but is shorter than Noor. Maya stands taller than Sam. "
        self.assertEqual(links.solve("order",facts+"Who is the tallest?"),"Noor")
        self.assertEqual(links.solve("order",facts+"Who is shortest?"),"Sam")
        self.assertEqual(links.solve("order",facts.replace("Sam","Zuri")+"Who is shortest?"),"Zuri")
        for bad in ("Maya is taller than Sam. Noor is taller than Sam.",
                    "Maya is taller than Sam. Sam is taller than Maya.",
                    "Maya is taller than Sam. Noor is faster than Maya.",
                    "Sam is shorter than Maya. Maya is taller than Sam."):
            with self.assertRaises(ValueError):
                links.solve("order",bad+" Who is tallest?")

    def test_replay_transfers_and_swaps(self):
        base = "Sam has the key. Nora holds the torch. Lina starts with the ring. "
        changes = "Nora and Sam swap items. Lina and Sam exchange what they hold. "
        self.assertEqual(links.solve("state",base+changes+"Who now has the torch?"),"Lina")
        self.assertEqual(links.solve("state",base+changes+"What does Nora have now?"),"key")
        steps = "Lina hands the object to Omar. Omar passes the item to Zara. "
        self.assertEqual(links.solve("state",base+steps+"Who is holding the ring?"),"Zara")
        for bad in ("Sam and Zara swap items.", "Sam passes the item to Lina.",
                    "Omar hands the object to Zara.", "Sam starts with the bag."):
            with self.assertRaises(ValueError):
                links.solve("state",base+bad+" Who now has the key?")

    def test_reverse_lookup_and_distractors(self):
        facts = ("The Elm ship flies a red flag. Zara owns the Oak ship. "
                 "Ships with blue flags sail to Paris. Maya owns the Elm ship. "
                 "Ships with red flags sail to Oslo. The Oak ship flies a blue flag. ")
        self.assertEqual(links.solve("reading",facts+"Where is Zara's ship going?"),"Paris")
        self.assertEqual(links.solve("reading",facts+"Whose ship sails to Oslo?"),"Maya")
        for bad in (facts.replace("Paris","Oslo"),facts.replace("The Oak ship flies a blue flag. ",""),
                    facts.replace("red flag.","gray flag."),facts.replace("Maya","Zara")):
            with self.assertRaises(ValueError):
                links.solve("reading",bad+"Who owns the ship bound for Oslo?")


if __name__=="__main__":
    unittest.main()
