"""Admission, repeat limits, and full causal budgets without private datasets."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER, Tokenizer
from model.nano26 import pilot_data as data


class PilotData(unittest.TestCase):
    def test_later_development_sibling_excludes_whole_article(self):
        rows = [np.array([BOS,i,EOS],np.uint16) for i in range(5)]
        dev = np.array([[*rows[2],*rows[4],BOS,BOS]],np.uint16)
        urls = ["first","second","first","third","third"]
        self.assertEqual(data._articles(urls,rows,dev),{"first","third"})
        with self.assertRaises(ValueError):
            data._articles(urls[:-1],rows,dev)
        with self.assertRaises(ValueError):
            data._articles(urls[:-1],rows[:-1],dev)
        with self.assertRaises(ValueError):
            data._articles(urls,rows,dev[:,:-3])

    def test_reserve_and_dedup_apply_to_whole_contrasts(self):
        good = [("k","Find a","red"),("k","Find b","blue")]
        examples = good + [
            ("k"," FIND  A ","red"),("k","Find c","green"),
            ("k","Find d","red"),("k","find 99","black"),
            ("k","Find e","protected"),("k","Find f","red"),
            ("k","Find g","green"),("k","Long answer"," x"*400),
        ]
        held = data.curated.Filter({"protected","find 12"})
        stats = {}
        accepted = data._admit([("instruction","test",2,examples)],Tokenizer(),held,stats,set())
        self.assertEqual(len(accepted["instruction"]),1)
        info = stats["instruction_test"]
        self.assertEqual([info[k] for k in ("rows","duplicate","oversized","reserved")],[2,2,2,4])
        for row in accepted["instruction"][0]:
            self.assertEqual(row.dtype,np.uint16)
            self.assertEqual(row[:2].tolist(),[BOS,USER])
            self.assertEqual(row[-1],EOS)
            self.assertEqual(row.tolist().count(ASSISTANT),1)

    def test_program_exclusions_preserve_meaningful_differences(self):
        key = data._program_body("def score(x, y): return min(x, y) + 1")
        self.assertEqual(key,data._program_body(
            "def other(b: int, a: int) -> int:\n    return min(b, a) + 1"))
        for expr in ("min(y, x) + 1", "max(x, y) + 1", "min(x, y) + 2", "min(x, y) - 1"):
            self.assertNotEqual(key,data._program_body(f"def score(x, y): return {expr}"))
        for bad in ("x = 1", "def f(x=1): return x", "def g(): return 1\nx = 0"):
            with self.assertRaises(ValueError):
                data._program_body(bad)

    def test_program_body_match_removes_the_whole_pair_in_every_source(self):
        tok, held = Tokenizer(),data.curated.Filter(set())
        blocked = {data._program_body("def inc(x): return x + 1")}
        sources = []
        for i,origin in enumerate(("21","22b")):
            hit = ("k",f"{origin} adjust","def adjust(n: int) -> int: return n+1")
            mate = ("k",f"{origin} subtract","def adjust(n): return n-1")
            good = [("k",f"{origin} add {n}",f"def change(n): return n + {n}") for n in (2,3)]
            sources.append(("code",origin,2,([hit,mate] if i else [mate,hit])+good))
        stats = {}
        accepted = data._admit(sources,tok,held,stats,blocked)
        self.assertEqual(len(accepted["code"]),2)
        for name in ("code_21","code_22b"):
            self.assertEqual([stats[name][k] for k in ("rows","body_matches","excluded_pairs")],[2,1,1])
        selected = [("code",r) for unit in accepted["code"] for r in unit]
        self.assertEqual(data._check_programs(selected,tok,blocked),4)
        selected.append(("code",next(data.encode_pairs(tok,[hit[1:]]))))
        with self.assertRaisesRegex(ValueError,"Development program body"):
            data._check_programs(selected,tok,blocked)
        with self.assertRaisesRegex(ValueError,"reserved bodies"):
            data._admit(sources,tok,held,{},set())

    def test_narratives_partition_intact_units_and_screen_both_versions(self):
        tok = Tokenizer()
        rows = [("k",f"cue\n\nScene {i} version {version}.\n\nQuestion {q}?",str(q))
                for i in range(386) for version in ("first","second") for q in (1,2)]
        sources = [("instruction","26",4,rows)]
        pool,prose = data.narratives(sources,tok,data.curated.Filter(set()))
        self.assertEqual(len(pool[0][-1]),384*4)
        bodies = [tok.decode(r[1:-1].tolist()) for r in prose]
        self.assertEqual(len(bodies),4)
        self.assertTrue(set(bodies).isdisjoint(q.split("\n\n")[1] for _,q,_ in pool[0][-1]))
        # Use an exact-only filter so that unrelated numeric variants stay eligible.
        class Screen:
            def matches(self,text):
                return text == bodies[1]
        _,remaining = data.narratives(sources,tok,Screen())
        self.assertEqual([tok.decode(r[1:-1].tolist()) for r in remaining],bodies[2:])

    def test_topic_needs_more_than_one_shared_word(self):
        url = "https://simple.wikipedia.org/wiki/Brown_bear"
        self.assertTrue(data._opening(url,"The brown bear is a large animal."))
        self.assertFalse(data._opening(url,"The bear is a large animal."))
        self.assertFalse(data._opening(url,"A brown bear eats foods including, roots and fruit."))

    def test_numeric_duplicate_spanning_both_article_sources(self):
        tok = Tokenizer()
        url = "https://simple.wikipedia.org/wiki/Brown_bear"
        other = next(f"{url}_(test_{i})" for i in range(100)
                     if not data.corpus.partition(f"{url}_(test_{i})"))
        text = ("The brown bear has 3 cubs in a den at the edge of a forest. "
                "The mother stays close to the young animals while they explore a nearby river bank "
                "and learn to climb over rocks.")
        variant = ("The brown bear has 2 cubs in a den at the edge of a forest. "
                   "Both cubs follow their mother when she goes searching for wild berries among "
                   "the trees near the cabin.")
        rows = [(url,np.array([BOS,*tok.encode(text),EOS],np.uint16))]
        with tempfile.TemporaryDirectory() as directory, patch.object(data.corpus,"DATA",Path(directory)):
            source = Path(directory)/data.corpus.FILES[0]
            source.write_text(json.dumps([other,tok.encode(variant)])+"\n")
            self.assertEqual(len(data._paragraphs(tok,[],data.curated.Filter(set()),{})),1)
            accepted = data._paragraphs(tok,rows,data.curated.Filter(set()),{})
            self.assertEqual([r.tolist() for r in accepted],[rows[0][1].tolist()])
            self.assertFalse(data._paragraphs(tok,rows,data.curated.Filter({data.shape(text)}),{}))

    def test_reading_alignment_and_spans(self):
        def pair(name):
            source = f"Write unknown if absent.\n\n{name} came home.\n\n"
            return [("k",source+"Who?",name),("k",source+"When?","unknown")]
        rows = pair("Jack")+pair("Jill")
        self.assertEqual(data._readings(rows),rows)
        for bad in (rows[:-1],rows[:2]*2,rows[:2]+rows[2:][::-1],
                    [("k",rows[0][1],"Jill")]+rows[1:]):
            with self.assertRaises(ValueError):
                data._readings(bad)

    @patch.object(data,"BUDGET",100)
    def test_exact_whole_rows_and_capped_passes(self):
        groups = {"code":[[np.array([BOS,USER,i,ASSISTANT,1,EOS],np.uint16)
                           for i in range(2)]]}
        # 34% requested code fits three whole pairs. The final four targets
        # must come from whole paragraphs rather than a partial turn.
        mix = dict(code=34, prose=66)
        prose = [np.array([BOS]+[i]*9+[EOS],np.uint16) for i in range(4)]
        rows,report = data._arm(mix,groups,prose)
        self.assertEqual(report,data._arm(mix,groups,prose)[1])
        self.assertEqual(sum(len(r)-1 for k,r in rows),100)
        stats = report["groups"]
        self.assertEqual(stats["code"]["targets"],30)
        self.assertEqual(stats["code"]["answer_targets"],12)
        self.assertEqual(stats["code"]["exposures"],{"3":2})
        self.assertEqual(stats["prose"]["exposures"],{"1":1,"2":3})
        with self.assertRaisesRegex(ValueError,"four passes"):
            data._arm(dict(code=41,prose=59),groups,prose)
        with self.assertRaisesRegex(ValueError,"two passes"):
            data._arm(mix,groups,prose[:3])
        with self.assertRaisesRegex(ValueError,"over-repeated"):
            data._summary(prose*3,2)


if __name__ == "__main__":
    unittest.main()
