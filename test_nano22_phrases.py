"""Standalone, manually written lessons. No held-out examples or model loading."""
import json
import unittest

from model.nano22 import phrases


ROWS = [
    ("arithmetic",
     "Define score(n: int, r: int) -> int. Starting with n, add r to it, then square it. Return the result.",
     "def score(n: int, r: int) -> int:\n    result = n + r\n    return result ** 2"),
    ("arithmetic",
     "Write a Python function adjust(amount, cost). Given amount of type int and cost of type int, "
     "subtract cost from it. Return the result.",
     "def adjust(amount, cost):\n    return amount - cost"),
    ("collection",
     "I need a Python helper named tally(batches: list[int]) -> int. Starting with batches, "
     "keep only even values, then sum the entries. Return the result.",
     "def tally(batches: list[int]) -> int:\n    result = [v for v in batches if v % 2 == 0]\n    return sum(result)"),
]


class Phrases(unittest.TestCase):
    def setUp(self):
        self.weights = json.loads(json.dumps(phrases.fit(ROWS)))
        self.header = "def net(total, fee):"
        self.request = ("Please implement net(total, fee). Given total of type int and fee of type int, "
                        "subtract fee from it, then square it. Return the result.")

    def test_recombine_and_rebind(self):
        expected = self.header + "\n    result = total - fee\n    return result ** 2"
        self.assertEqual(phrases.predict(self.weights,self.request,self.header),expected)
        changed = self.request.replace("subtract fee from","add fee to")
        self.assertEqual(phrases.predict(self.weights,changed,self.header),expected.replace(" - "," + "))
        self.assertIsNone(phrases.predict(phrases.fit(ROWS[1:]),self.request,self.header))
        self.assertEqual(phrases.fit(reversed(ROWS)),self.weights)

    def test_typed_composition(self):
        text = ("Please code count_cost(invoices: list[int]) -> int. Starting with invoices, "
                "sum the entries and then square it. Return the result.")
        header = "def count_cost(invoices: list[int]) -> int:"
        self.assertEqual(phrases.predict(self.weights,text,header),
                         header + "\n    result = sum(invoices)\n    return result ** 2")
        for typ in ("str","float","list[str]","int"):
            self.assertIsNone(phrases.predict(self.weights,text.replace("list[int]",typ),
                                               header.replace("list[int]",typ)))
        self.assertIsNone(phrases.predict(self.weights,text.replace(" -> int"," -> str"),
                                           header.replace(" -> int"," -> str")))

    def test_decline_conflicting_training_and_invalid_labels(self):
        kind,prompt,source = ROWS[1]
        conflict = phrases.fit(ROWS+[(kind,prompt,source.replace(" - "," + "))])
        self.assertIsNone(phrases.predict(conflict,self.request,self.header))
        for bad in (source.replace("amount - cost","42"),source.replace("return","print"),
                    source.replace("amount - cost","open('a')"),
                    source.replace("adjust","bill")):
            with self.assertRaises(ValueError):
                phrases.fit([(kind,prompt,bad)])

    def test_reject_partial_match_bad_binding_and_unrequested_actions(self):
        for text in (
            self.request+" # extra", self.request+" Then print the result.",
            self.request+"\n>>> net(3, 2)\n1", self.request+"\nassert net(3, 2) == 1",
            self.request.replace("fee from","Fee from"),
            self.request.replace("subtract","do not subtract"),
            self.request.replace("fee of type int","fee of type str"),
            self.request.replace("square it","square it and reset all counters"),
            self.request.replace("square it","subtract fee from total"),
            self.request.replace("net(total, fee)","net(fee, total)"),
            self.request.replace("square it","sum the entries"),
            self.request.replace("subtract fee from it","divide it by fee"),
            self.request*80, None,
        ):
            self.assertIsNone(phrases.predict(self.weights,text,self.header),text)
        for name in ("open","eval","__name__","total","sum"):
            self.assertIsNone(phrases.predict(self.weights,self.request.replace("fee",name),
                                               self.header.replace("fee",name)))
        self.assertIsNone(phrases.predict(self.weights,self.request,"def net(t, f):"))
