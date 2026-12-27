"""A change to lesson boundaries or selection must not masquerade as a matched study."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from model.nano.tokenizer import BOS, EOS, USER, ASSISTANT
from model.nano38 import learning as l, prepare as p, runtime, train
from model.nano38 import __main__ as cli


class CurriculumTests(unittest.TestCase):
    def test_only_content_and_eos_count(self):
        rows = [np.array([BOS,32,61,EOS]),np.array([BOS,USER,11,ASSISTANT,15,EOS])]
        x,w,total,answers = l.batch(rows,16,[0,1])
        self.assertEqual((total,answers),(6,2))
        self.assertEqual(list(w[0,:5]),[1,1,1,0,0])
        self.assertEqual(list(w[1,:7]),[0,1,0,33,33,0,0])
        self.assertEqual(w.sum(),70)
        self.assertEqual(list(x[:,5]),[BOS,EOS])
        self.assertEqual(p.targets(rows[1]),(3,2))
        self.assertEqual(p.targets(rows[0]),(3,0))

    def test_whole_records_reused_at_most_twice(self):
        rows = [np.array([BOS,1,EOS]),np.array([BOS,2,3,EOS])]
        kept,m = p.take(rows,6)
        self.assertEqual((len(kept),m["targets"],m["unique"]),(3,7,2))
        self.assertRaises(ValueError,p.take,rows,11)

    def test_variable_width_covers_every_row_once(self):
        rows = [list(range(n)) for n in (2,17,18,385,136,134,75,63,15)]*45
        groups = l.schedule(rows)
        self.assertEqual(groups,l.schedule(rows))
        self.assertEqual(sorted(i for _,g in groups for i in g),list(range(len(rows))))
        for w,g in groups:
            self.assertLessEqual(w*len(g),l.CAP)
            self.assertLessEqual(max(len(rows[i])-1 for i in g),w)
        self.assertRaises(ValueError,l.schedule,[[0]*386])

    def test_rename_preserves_reference_and_skips_ambiguous_signature(self):
        spec = p.coding.examples()[0][1]
        original = p.coding.render(spec)
        q,a = p.rename("Implement process(values)",spec,0)
        self.assertEqual(q,"Implement map_values(values)")
        self.assertEqual(a.replace("map_values","process"),original)
        self.assertIsNone(p.rename("Use process to process(values)",spec,0))
        self.assertIsNone(p.rename("Do something",spec,0))

    def test_missing_and_keep_are_distinct(self):
        old = dict(replay=[],train_code=[],arithmetic=[])
        pool = p.pool(old,dict(paragraphs=[]),[("missing","Where?","unknown"),("prior","What?",None)])
        self.assertEqual(pool["missing"],[("Where?"," unknown")])
        self.assertFalse(pool["reading"])

    def test_reference_totals_and_group_bounds(self):
        manifest = runtime.read(p.PIN)
        self.assertEqual(set(manifest["groups"]),set(p.MIX))
        for name,item in manifest["groups"].items():
            self.assertLess(item["targets"]-p.MIX[name]*50000,385)
            self.assertGreaterEqual(item["targets"],p.MIX[name]*50000)
        train.validate_budget(dict(targets=5000382,answer_targets=360604))
        self.assertRaises(ValueError,train.validate_budget,dict(targets=5000382,answer_targets=0))

    def test_selection_respects_losses_before_gains_then_prose(self):
        a = dict(before={},order="a",targets=10,answer_targets=1,steps=1,
                 after=dict(article=1,tasks=1,lost=0,loss=7))
        b = dict(a,after=dict(article=5,tasks=8,lost=1,loss=4))
        arms = dict(last_two=a,full=b)
        self.assertEqual(l.choose(arms),"last_two")
        b["after"]["lost"] = 0
        self.assertEqual(l.choose(arms),"full")
        a["after"] = dict(b["after"],loss=2)
        self.assertEqual(l.choose(arms),"last_two")
        for field in ("order","steps","answer_targets","before","targets"):
            changed = deepcopy(arms)
            changed["full"][field] = None
            self.assertRaises(ValueError,l.choose,changed)
        self.assertRaises(ValueError,l.choose,dict(full=b))

    def test_cli_bad_limit_blank_missing_bundle_never_load_weights(self):
        from contextlib import redirect_stderr
        from io import StringIO
        with redirect_stderr(StringIO()), patch.object(cli,"model_session") as acquire:
            for argv in (["--ask"," "],["--ask","x","--max-tokens","385"],["--ask","x","--check"]):
                with self.assertRaises(SystemExit) as error:
                    cli.main(argv)
                self.assertEqual(error.exception.code,2)
            with patch.object(runtime,"PIN",Path("no-such-checkpoint")):
                self.assertRaises(SystemExit,cli.main,["--check"])
            acquire.assert_not_called()
