"""Check 3.3 admission from synthetic examples and public training text only."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import evals
from model.nano.tokenizer import ASSISTANT, EOS, Tokenizer
from model.nano33 import lessons, prepare


P = "At the meeting, Abigail held the pen while Brandon read the minutes."
Q, R = "Who held the pen?", "Who read the minutes?"
A, B = "Abigail", "Brandon"
LEFT, RIGHT = (P, Q, A, B), (P, R, B, A)
SWAP = ("At the meeting, Brandon held the pen while Abigail read the minutes.", Q, B, A)


def paired():
    with patch.object(lessons.narratives,"training",return_value=[LEFT,RIGHT]), \
            patch.object(lessons,"inherited",return_value=[]):
        return list(lessons.contrasts())


class Contrasts(unittest.TestCase):
    def test_both_interventions_and_corruption(self):
        for right in (RIGHT,SWAP):
            lessons.verify_pair(LEFT,right)
        for bad in ((P,Q,B,A),(P,R,A,B),(P,R,B,B),(P,R,"other",A),
                    (SWAP[0],R,B,A),(P,"Did Abigail hold it?",B,A),
                    (SWAP[0]+" A bird chirped.",Q,B,A),(SWAP[0]+" Abigail.",Q,B,A)):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                lessons.verify_pair(LEFT,bad)

    def test_balanced_instruction_order(self):
        seen = set()
        orders = Counter()
        for dev in (False,True):
            with patch.object(lessons,"inherited",return_value=[]):
                groups = list(lessons.contrasts(dev))
            self.assertEqual(len(groups),96 if dev else 4608)
            for group in groups:
                self.assertEqual(len(group),4)
                (_,_,a,b),_,_,_ = group
                self.assertEqual([(gold,foil) for _,_,gold,foil in group],[(a,b),(a,b),(b,a),(b,a)])
                for i,(kind,q,_,_) in enumerate(group):
                    self.assertEqual(kind,"dev" if dev else "authored")
                    self.assertNotIn(prepare.normal(q),seen)
                    seen.add(prepare.normal(q))
                    if not dev:
                        matches = [s for s in lessons.INSTRUCTIONS if s in q]
                        self.assertEqual(len(matches),1)
                        q = q.replace(matches[0],"")
                    # The authored question contains neither candidate word.
                    first = q.index("?") < min(q.index(" "+a),q.index(" "+b))
                    self.assertEqual(first,bool(i%2))
                    orders[kind,first] += 1
        for kind in ("authored","dev"):
            self.assertEqual(orders[kind,True],orders[kind,False])

    def test_rehearsal_discards_all_answers_and_excludes_prior_reading(self):
        fake = SimpleNamespace(
            rows=lambda:[("prior","Old evidence.","a"),("prior","Old reading.","b"),
                         ("code","Return the function.","old code"),("extra","Count.","4"),
                         ("evidence","New evidence.","a")],
            prior=SimpleNamespace(rows=lambda:[("evidence","Old evidence.","x")],
                                  prior=SimpleNamespace(training=lambda:[("reading","Old reading.","y")])))
        with patch.object(lessons,"previous",fake), \
                patch.object(lessons.narratives,"training",return_value=[LEFT]):
            rows = list(lessons.rehearsal())
        self.assertEqual([q for kind,q,a,b in rows if kind=="prior"],["Return the function.","Count."])
        self.assertEqual(len({prepare.normal(q) for _,q,*_ in rows}),len(rows))
        self.assertTrue(all(a is None and b is None for _,q,a,b in rows))
        self.assertEqual({kind for kind,*_ in rows},{"prior","format","logic"})
        self.assertGreaterEqual(sum(kind=="logic" for kind,*_ in rows),1200)


class Admission(unittest.TestCase):
    def test_span_labels_and_prompt_only_rows(self):
        groups = paired()+[[(k,"Write a sentence.",None,None)] for k in ("prior","logic","format")]
        enc,excluded = prepare.encoded(groups)
        self.assertFalse(excluded)
        tok = Tokenizer()
        for (kind,q,a,b),(seq,n,source,foil) in zip((r for g in groups for r in g),enc,strict=True):
            ids = seq.tolist()
            self.assertEqual(ids[n],ASSISTANT)
            self.assertEqual(tok.decode(ids[2:n]),q)
            if not a:
                self.assertEqual((len(ids),source,foil),(n+1,-1,-1))
                continue
            gold = tok.encode(" "+a)
            other = tok.encode(" "+b)
            self.assertEqual(ids[source:source+len(gold)],gold)
            self.assertEqual(ids[foil:foil+len(other)],other)
            self.assertLessEqual(max(source+len(gold),foil+len(other)),n)
            self.assertEqual(ids[n+1:],gold+[EOS])
        with self.assertRaises(ValueError):
            prepare.encoded([[("logic","Check this.",None,B)]])

    def test_reject_whole_group_for_missing_duplicate_or_overlong_member(self):
        good,bad = paired()
        kind,q,a,b = bad[-1]
        for broken in (q+" "+a+".",q.replace(b,"Alex"),q+" word"*256):
            group = [*bad[:-1],(kind,broken,a,b)]
            with redirect_stdout(StringIO()):
                kept,record = prepare.admit([group,good])
            self.assertEqual(kept,[good])
            self.assertEqual(record["excluded"],[0])
            self.assertEqual(record["digest"],prepare.digest([good]))
            self.assertEqual(record["counts"],{"authored":4})
            with self.assertRaisesRegex(ValueError,"alignment"):
                prepare.encoded([group])

    def test_split_integrity_and_no_holdout_access(self):
        groups = paired()
        inputs = {"code":"pinned"}
        pin = Mock()
        test = Mock(side_effect=AssertionError("Holdout loaded during training"))
        record = dict(sources=inputs,training=dict(excluded=[0],digest=prepare.digest(groups[1:])))
        with patch.object(evals,"nano33_blind",SimpleNamespace(rows=test),create=True), \
                patch.object(prepare,"PIN",pin),patch.object(prepare,"examples",return_value=groups), \
                patch.object(prepare,"sources",return_value=inputs):
            pin.read_text.return_value = json.dumps(record)
            self.assertEqual(len(prepare.training()),4)
            for modified in (dict(record,sources={}),
                             dict(record,training=dict(excluded=[1],digest=record["training"]["digest"])),
                             dict(record,training=dict(excluded=[0,2],digest=record["training"]["digest"]))):
                pin.read_text.return_value = json.dumps(modified)
                with self.assertRaises(ValueError):
                    prepare.training()
            test.assert_not_called()

    def test_freeze_refuses_mismatched_crossover_before_loading_training(self):
        rows = [dict(style=style,passage=str(i),expected=A,choices=[A,B],prompt=style+str(i))
                for style in ("first","second") for i in range(80)]
        rows[-1]["expected"] = B
        with patch.object(evals,"nano33_blind",SimpleNamespace(rows=lambda:rows),create=True), \
                patch.object(prepare,"sources",return_value={}),patch.object(prepare,"examples") as examples:
            with self.assertRaisesRegex(ValueError,"crossover"):
                prepare.freeze()
            examples.assert_not_called()
