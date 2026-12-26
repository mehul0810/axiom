"""CPU checks for the 100M data and training contract."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from model.nano.tokenizer import BOS, EOS, USER, ASSISTANT
from model.nano11 import lessons, prepare, train
from model.nano11.collect import QUOTAS


class CurriculumTests(unittest.TestCase):
    def test_budget_and_rehearsal(self):
        self.assertEqual([sum(s) for s in prepare.STAGES.values()], [25,45,20,10])
        self.assertEqual(list(map(sum,zip(*prepare.STAGES.values()))),list(QUOTAS.values()))
        self.assertTrue(all(min(s[0],*s[3:7])>0 for s in prepare.STAGES.values()))

    def test_weights_reset_and_skip_padding(self):
        batch = np.array([[BOS,1,2,EOS,BOS,USER,3,ASSISTANT,4,EOS,BOS,USER,5,ASSISTANT,8,EOS,BOS]])
        np.testing.assert_array_equal(train.weights(batch),
            [[1,1,1,0,.25,.25,.25,1,1,0,.25,.25,.25,1,1,0]])
        self.assertEqual(np.sum(train.weights(batch,0)),7)

    def test_packing_preserves_all_targets(self):
        rows = [[BOS,USER,1,ASSISTANT,2,EOS],[BOS,3,4,EOS],[BOS,5,6,7,EOS]]
        a = prepare.packed(rows,9)
        self.assertEqual(a.shape,(2,10))
        self.assertEqual(np.count_nonzero(a!=BOS),12)
        with self.assertRaises(ValueError):
            prepare.packed(rows,4)

    def test_overlap_screen(self):
        screen = prepare.Screen(["simple question", "one two three four five six seven eight nine ten eleven twelve extra"])
        self.assertTrue(screen.matches("simple question"))
        self.assertTrue(screen.matches("preface one two three four five six seven eight nine ten eleven twelve"))
        self.assertFalse(screen.matches("another question"))

    def test_corrupt_pool_record(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"test"
            for bad in ([7,BOS,42,EOS],[3,BOS,16384,EOS],[3,BOS,1,1]):
                path.write_bytes(np.asarray(bad,"<u2").tobytes())
                with self.assertRaises(ValueError):
                    list(prepare.read_rows(path))

    def test_rational_and_determinism(self):
        self.assertEqual(lessons.rational("(23 + 7) / 3"),10)
        for kind in ("math","logic","format","schema"):
            a = lessons.records(kind,3)
            b = lessons.records(kind,3)
            for _ in range(100):
                row = next(a)
                self.assertEqual(row,next(b))
                self.assertTrue(all(s.strip()==s and s for s in row))

    def test_step_order_and_partial_batches(self):
        rows = {f"train-{w}":range(9) for w in prepare.STAGES}
        steps = train.schedule(rows)
        for w in prepare.STAGES:
            self.assertEqual([i for size,lo,hi in steps if size==w for i in range(lo,hi)],list(range(9)))

    def test_recovery_detects_counter_drift(self):
        data = {f"train-{w}":np.array([[BOS,2,EOS]]) for w in prepare.STAGES}
        steps = train.schedule(data)
        meta = dict(targets=2,hold=False,validation=[dict(step=1,targets=2)])
        train.verify_progress(data,steps,1,meta)
        for key,bad in (("targets",3),("hold",True)):
            with self.assertRaises(ValueError):
                train.verify_progress(data,steps,1,dict(meta,**{key:bad}))


class DecisionTests(unittest.TestCase):
    def test_paired_threshold_and_categories(self):
        from evals.nano11_gate import paired
        a = [dict(id=str(i),suite=str(i%4),passed=False) for i in range(6)]
        b = [dict(row,passed=True) for row in a]
        self.assertEqual(paired(a,a)["p"],1.)
        self.assertEqual(paired(a,b)["p"],.03125)
        self.assertEqual(paired(a,b)["improved_categories"],4)
        self.assertEqual(paired(b,a)["improved_categories"],0)
        with self.assertRaises(ValueError):
            paired(a,b[::-1])

    def test_pinned_manifest_and_sources(self):
        import json
        from model.nano11.collect import source_hashes
        from model.nano11.sources import digest
        m = json.loads((train.HERE/"experiment.json").read_text())
        self.assertEqual(m["preparation"],digest(train.HERE/"prepare.py"))
        for group, pool in m["pools"].items():
            self.assertEqual(pool["sources"],source_hashes(group))
        self.assertEqual(sum(row["targets"] for row in m["categories"].values()),100001849)
