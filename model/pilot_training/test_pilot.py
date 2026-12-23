import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pilot import folder
from plan import blocked, chunks, schedule, WINDOW


class ByteTokenizer:
    def decode(self, ids):
        return bytes(map(int, ids)).decode()


class PilotTest(unittest.TestCase):
    def test_boundary_target_filtered(self):
        # A held document starts on the last target of the first window.
        stream = np.zeros(WINDOW*4, dtype=np.int32)
        stream[::WINDOW] = 256
        stream[WINDOW-1::WINDOW] = 257
        docs = iter(f'x {WINDOW} {i}' for i in range(4))
        dev = [dict(source_hash='1', ids=[256,258,65,259,66,257],start=4)]
        offsets,spec = chunks(stream, docs, 1, dev, ByteTokenizer())
        self.assertEqual([2*WINDOW],offsets)
        self.assertEqual(1,spec['excluded_docs'])
        self.assertEqual(2,spec['skipped_windows'])
        self.assertEqual(hashlib.sha256(stream[2*WINDOW+1:3*WINDOW+1].tobytes()).hexdigest(),
                         spec['targets_sha256'])

    def test_normalized_followup(self):
        doc = np.array([256,258,65,259,66,258,32,67,32,259,68,257])
        self.assertTrue(blocked(doc, 'x', set(), {'c'}, ByteTokenizer()))
        self.assertFalse(blocked(doc, 'x', set(), {'d'}, ByteTokenizer()))

    def test_schedule(self):
        row = dict(ids=[256,258,65,259,66,258,67,259,68,257],start=8)
        rows = [row, dict(row,all_turns=True)]
        order,stats = schedule(rows,2)
        self.assertEqual(sorted(order),[0,1])
        self.assertEqual(5,stats['targets'])
        self.assertEqual((order,stats),schedule(rows,2))

    def test_output_protection(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for name in ('../foo','a/b',''):
                with self.assertRaises(ValueError):
                    folder(root,name,False)
            path = folder(root,'ok',False)
            (path/'states').mkdir(parents=True)
            for name in ('spec.json','lock'):
                (path/name).touch()
            self.assertEqual(path,folder(root,'ok',True))
            with self.assertRaises(ValueError):
                folder(root,'ok',False)
            (path/'states/link').symlink_to(root)
            with self.assertRaises(ValueError):
                folder(root,'ok',True)
