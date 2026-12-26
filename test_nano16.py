"""CPU contracts for the 1.6 curriculum, constrained inference and paired gate."""
from copy import deepcopy
import json
from pathlib import Path
from random import Random
import sys
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

import numpy as np

from model.nano11.prepare import Screen
from model.nano11.sources import digest
from model.nano14.digits import STATES
from model.nano16 import induce,lessons,prepare,program,runtime,story,train


class Numeric(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = induce.fit(Screen(set()))
        cls.table = [[-1,0] for _ in range(STATES)]
        induce.extend(cls.table)
        # New learned emissions supplement, never overwrite, the frozen table.
        from model.nano14.batches import targets
        for x in range(100):
            for y in range(100):
                for op in ("+","-"):
                    if op=="-" and x<y:
                        continue
                    for i,d,c in targets([x,y],[op])[1]:
                        cls.table[i] = [d,c]

    def read(self,q):
        return program.predict_program(q,self.rules,self.table)

    def test_two_independent_products_and_scopes(self):
        self.assertEqual(self.read("Calculate 3*9 - 4*5."),"7")
        self.assertEqual(self.read("20 - (11 - 3)"),"12")
        self.assertEqual(self.read("20 - 11 - 3"),"6")
        self.assertEqual(self.read("2 × (9 + 5)"),"28")
        self.assertEqual(self.read("x=6\ny=x+2\nx*=3\nprint(x-y)"),"10")
        self.assertEqual(self.read("let t=2; t+=3; console.log(t*4)"),"20")
        self.assertIsNone(program.predict_program("4 * 7",self.rules,[[-1,0]]*STATES))
        self.assertRaises(ValueError,induce.extend,[[1,1]]*STATES)

    def test_unsupported_or_ambiguous_must_defer(self):
        for q in ("print(open('x').read()+4+3)", "print(7); print(8)", "4**2",
                  "x=7; print(y+8)", "1000+2", "2-9", "1//0", "6/2", "1.5+1",
                  "Is 4 + 6 even? Reply yes or no.", "When is the meeting on 12-11?",
                  "Square the sum 3 + 4.", "x = 8 // 2\nconsole.log(x)",
                  "const i = 4; i += 3; console.log(i)", "9+"*60+"5",
                  "(" * 40+"2+4"+")"*40,"Return JSON containing 4+5."):
            with self.subTest(q=q):
                self.assertIsNone(self.read(q))

    def test_story_intermediates(self):
        self.assertEqual(story.decode(self.table,["17","30","3","8"],
                         ["ignore","start","group-","*"]),"6")
        with self.assertRaises(program.Invalid):
            story.decode(self.table,["30","3","8"],["start","group-","+"])

    def test_wrong_actor_or_unit_or_query(self):
        q = "Ravi has 40 books. Ravi sells 3 books. Ravi gives away 5 books. How many books remain?"
        plan = ["start","-","-"]
        lessons.verify(q,plan,"32")
        for bad in (q.replace("Ravi sells","Nico sells"), q.replace("3 books","3 pens"),
                    q.replace("books remain","pens remain")):
            with self.assertRaises(ValueError):
                lessons.verify(bad,plan,"32")
        with self.assertRaises(ValueError):
            lessons.verify(q,plan,"33")
        with self.assertRaises(ValueError):
            lessons.verify(q,["start","+","-"],"32")

    def test_pairs_are_interventions(self):
        for stage in range(3):
            source = lessons.pairs(Random(579),stage)
            for _ in range(50):
                a,b = next(source)
                x,y = lessons.encoded(a)
                i,j = lessons.encoded(b)
                self.assertNotEqual(x,i)
                self.assertNotEqual(y,j)
                self.assertNotEqual(a[2],b[2])

    def test_selection_uses_current_model(self):
        x = np.array([[1]])
        pool = [(x,np.array([y])) for y in (0,0,1,1)]
        w = np.zeros((2,2),np.float32)
        for label in (0,1):
            w[1,label] = 5+label
            misses,indices = train.priority(w,pool)
            self.assertEqual(misses.tolist(),[label==1,label==0])
            self.assertEqual(indices[0],1-label)


class Frozen(unittest.TestCase):
    def test_sources(self):
        pin = json.loads(runtime.PIN.read_text())
        self.assertEqual(train.sources(),pin["training"]["sources"])
        for path,sha in pin["data_sources"].items():
            self.assertEqual(digest(prepare.HERE/path),sha)
        self.assertEqual(digest(prepare.HERE.parents[1]/"evals/nano16_worker.py"),pin["worker"])
        self.assertEqual(pin["selected"],"fixed")
        for trial in pin["training"]["rounds"]:
            for field in ("quantities","updates"):
                self.assertEqual(trial["adaptive"][field],trial["fixed"][field])
            self.assertNotEqual(trial["adaptive"]["selected_sha256"],trial["fixed"]["selected_sha256"])

    def test_familiar_requires_both_arms(self):
        sys.path.insert(0,str(Path(__file__).parent/"src"))
        from evals import nano16
        pin = json.loads(runtime.PIN.read_text())
        r = json.loads(nano16.FAMILIAR.read_text())
        for row in nano16.familiar(r,pin).values():
            self.assertEqual((row["total"],row["losses"]),(1792,0))
        broken = deepcopy(r)
        broken["counts"].pop(nano16.worker.KEYS[-1])
        with self.assertRaises(ValueError):
            nano16.familiar(broken,pin)
        r["counts"][nano16.worker.KEYS[0]]["original"]["changed"] = -1
        with self.assertRaises(ValueError):
            nano16.familiar(r,pin)

    def test_installation_integrity(self):
        pin = json.loads(runtime.PIN.read_text())
        with patch.object(runtime,"identity",return_value=pin["package"]):
            self.assertEqual(runtime.verify(),pin)
        altered = deepcopy(pin["package"])
        altered["files"]["fixed.npy"] = "0"*64
        with patch.object(runtime,"identity",return_value=altered):
            with self.assertRaises(ValueError):
                runtime.verify()

    def test_equal_quantity_budget_and_distinct_pairs(self):
        fixed = list(range(train.CHOOSE))
        pool = [(None,[1]*(3+(i%3))) for i in range(train.POOL) for _ in range(2)]
        order = np.arange(train.POOL-1,-1,-1)
        adaptive = train.balanced(fixed,order,pool)
        self.assertEqual(len(set(adaptive)),len(fixed))
        self.assertNotEqual(adaptive,fixed)
        self.assertEqual(adaptive[:len(fixed)//2],fixed[:len(fixed)//2])
        self.assertEqual(sorted(len(pool[2*i][1]) for i in adaptive),
                         sorted(len(pool[2*i][1]) for i in fixed))

    def test_changed_raw_identity_is_rejected(self):
        sys.path.insert(0,str(Path(__file__).parent/"src"))
        from evals import nano16
        cases = [{"id":"synthetic","prompt":"11 * 6"}]
        with TemporaryDirectory() as tmp,patch.object(nano16.public,"CACHE",Path(tmp)):
            path = nano16.output("sim").with_suffix(".raw.json")
            pin = {"mlx":"test"}
            arms = [dict(cases=[dict(id="synthetic",answer="66")],mode=mode,
                         model=k,mlx="test",provenance=pin)
                    for k,mode in zip(nano16.worker.KEYS,("fixed","adaptive"),strict=True)]
            packet = nano16.base.protocol(cases)
            path.write_text(json.dumps(dict(packet=packet,arms=arms)))
            self.assertEqual(nano16.raw("sim",cases,pin),arms)
            with self.assertRaises(ValueError):
                nano16.raw("sim",[dict(id="synthetic",prompt="11*7")],pin)
            arms[1]["cases"][0]["id"]="wrong"
            path.write_text(json.dumps(dict(packet=packet,arms=arms)))
            with self.assertRaises(ValueError):
                nano16.raw("sim",cases,pin)
