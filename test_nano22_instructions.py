"""Audit the paired writing, reading and decision lessons without a model."""
from collections import Counter
import json
import re
import unittest

from model.nano22 import instructions as data


class InstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train,cls.dev = data.build()

    def test_complete_contrasts_and_budget(self):
        tok = data.Tokenizer()
        prompts,answers = set(),set()
        for rows,n in ((self.train,450),(self.dev,12)):
            self.assertEqual(Counter(k for k,q,a in rows),dict.fromkeys(data.FAMILIES,n))
            for (k,q,a),(key,other,b) in zip(rows[::2],rows[1::2],strict=True):
                self.assertEqual(key,k)
                self.assertNotEqual(a,b)
                self.assertNotEqual(q,other)
            for k,q,a in rows:
                self.assertNotIn(data.normal(q),prompts)
                self.assertNotIn(data.normal(a),answers)
                prompts.add(data.normal(q))
                answers.add(data.normal(a))
                self.assertLessEqual(4+len(tok.encode(q))+len(tok.encode(a)),384)
        self.assertGreaterEqual(sum(len(tok.encode(a)) for _,_,a in self.train),100000)
        for pool in (data.PEOPLE,data.THINGS,data.PROJECTS):
            self.assertFalse(set(pool[0].split()) & set(pool[1].split()))

    def test_development_combinations(self):
        for dev,rows in enumerate((self.train,self.dev)):
            for kind,q,a in rows:
                if kind=="roster":
                    entries = re.findall(r"Ticket (\d+) \((\w+)\) belongs to (\w+)",q)
                    state = re.search(r"only (open|closed)",q)[1]
                    expected = [(int(i),p) for i,status,p in entries if state==status]
                    self.assertEqual([(obj["id"],obj["owner"]) for obj in json.loads(a)],
                                     sorted(expected,reverse=bool(dev)))
                elif kind=="custody":
                    events = re.findall(r"(\w+) gave the (\w+) to (\w+)",q)
                    self.assertEqual(len(events),6 if dev else 4)
                    target = re.search(r"ended up with the (\w+)",q)[1]
                    owners = [y for x,item,y in events if item==target]
                    self.assertEqual(a.split()[0],owners[-1])
                elif kind=="redact":
                    prompt,source = q.splitlines()
                    name = re.search(r"occurrence of (\w+)",prompt)[1]
                    site = re.search(r'"([^"]+)" with \[site\]',prompt)[1]
                    self.assertEqual(site.endswith(" Hall"),bool(dev))
                    self.assertEqual(a,source.replace(site,"[site]").replace(name,"[person]"))

    def test_quantities_and_decisions(self):
        for kind,q,a in self.train+self.dev:
            if kind=="choice":
                limit = int(re.search(r"within (\d+) days",q)[1])
                offers = re.findall(r"(\w+) costs \$(\d+) and takes (\d+) days",q)
                _,name = min((int(price),name) for name,price,days in offers if int(days)<=limit)
                self.assertEqual(name,a.split()[1])
            elif kind=="total":
                need,size = map(int,re.findall(r"\d+",q))
                n,qty,each,supplied,extra,request = map(int,re.findall(r"\d+",a))
                self.assertTrue((n-1)*size<need<=n*size)
                self.assertEqual((n,size,need,supplied),(qty,each,request,need+extra))
            elif kind=="exception":
                self.assertEqual(a.startswith("No,"),"does not have" in q)
            elif kind=="schedule":
                h,m,x,y,z,rest = map(int,re.findall(r"\d+",q)[:6])
                end = (60*h+m+x+y+z+2*rest)
                self.assertTrue(a.endswith(f"{end//60:02d}:{end%60:02d}."))

    def test_communication_and_edits(self):
        for kind,q,a in self.train+self.dev:
            if kind=="update":
                person = re.search(r"Address (\w+) by name",q)[1]
                self.assertIn(person,a)
                self.assertEqual("send" in a," is approved." in q)
                self.assertEqual("on hold" in a,"on hold" in q)
            elif kind=="invitation":
                day = re.search(r"only free on (\w+)",q)[1]
                self.assertIn(day,a)
                self.assertEqual(a.endswith("?"),f"on {day} at" not in q.split("?")[0])
            elif kind=="copyedit":
                self.assertEqual("kept a copy" in a,"simple past" in q)
                self.assertNotIn("reciept",a)
                self.assertTrue(a.endswith("receipt."))

    def test_reject_mutated_answers(self):
        cases = [
            ("Hi Ana, it is pending. I’ll check again.", "Hi Ana, I’ll send it.",dict(need=("Ana",),omit=("send",))),
            ("The team kept a copy.", "The team keep an copy.",dict(exact="The team kept a copy.")),
            ("Lena has the cups.", "Max has the cups.",dict(need=("Lena",),sentences=1)),
            ('[{"id":1}]','[{"id":true}]',dict(obj=[{"id":1}])),
            ("Order 5 packs.", "Order 4 packs.",dict(need=("5 packs",))),
            ("Thank you. I can join.", "Thank you. I can join. See you.",dict(sentences=2)),
        ]
        for good,bad,rules in cases:
            with self.subTest(good=good):
                data.check(good,**rules)
                with self.assertRaises(ValueError):
                    data.check(bad,**rules)
