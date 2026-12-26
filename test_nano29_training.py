"""Data, phase accounting, auxiliary supervision and development policy."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER, Tokenizer
from model.nano29 import prepare,programs,runtime,train
from model.nano_lab import corpus,curriculum


class TrainingTests(unittest.TestCase):
    def test_document_quality_and_disjoint_sources(self):
        t = ("A river flowed very slowly through tall trees and disappeared around the hill. "
             "At the end of a long morning we stopped by a small wooden bridge.")
        self.assertTrue(corpus.quality(t))
        self.assertFalse(corpus.quality(t.replace("river","knife")))
        self.assertFalse(corpus.quality(t.replace("river","gallows")))
        self.assertFalse(corpus.quality(t.replace("hill. At","hill and Mr. Lee said at")))
        self.assertFalse(corpus.quality(t.replace("bridge.","bridge")))
        data = {"a":[t],"b":[t.replace("bridge","tower")]}
        with self.assertRaisesRegex(ValueError,"empty"):
            corpus.documents(data,{"a":"test","b":"train"},Tokenizer(),prepare.Filter(set()))

    def test_algorithm_split_and_source_indices(self):
        rows = programs.examples()
        dev,train_rows = prepare.code_split(rows)
        source = {r["prompt"]:r["family"] for r in rows}
        groups = [{source[q] for _,q,_ in v} for v in (dev,train_rows)]
        self.assertEqual([len(g) for g in groups],[8,40])
        self.assertTrue(groups[0].isdisjoint(groups[1]))
        self.assertEqual(sum(k=="repair" for k,_,_ in dev),2)
        story = dict(expression=[0,2,1,"+","-"],facts=[12,4,2],index=2)
        self.assertEqual(prepare.labels(story,"compute"),[2,1,0])
        self.assertEqual(prepare.labels(story,"extract"),[2,-1,-1])
        with self.assertRaises(ValueError):
            prepare.labels(dict(story,expression=[0,5,"+"]),"compute")

    def test_full_masks(self):
        seqs = [[BOS,USER,6,ASSISTANT,7,EOS],[BOS,USER,7,6,ASSISTANT,5,7,EOS]]
        x,mask = curriculum.batch(seqs,False)
        self.assertEqual(x[:,1:][mask.astype(bool)].tolist(),[7,EOS,5,7,EOS])
        self.assertEqual(mask.argmax(1).tolist(),[3,4])
        x,mask = curriculum.batch([[BOS,9,8,EOS],[BOS,7,EOS]],True)
        self.assertEqual(x[:,1:][mask.astype(bool)].tolist(),[9,8,EOS,7,EOS])

    def test_select_on_complete_answers_including_eos(self):
        values = tuple(np.array(v) for v in ([0,0,1],[1,2,3],[1,2,4],[.4,.8,.1],
                       [1.,1.,1.],[1,7,3],[.9,.5,.8],[.1,2.,.2]))
        self.assertEqual(curriculum.summarize(values,None)[0],{0})
        self.assertEqual(curriculum.summarize(values,-2.)[0],{1})
        self.assertEqual(curriculum.summarize(values,.5)[0],{0,1})
        self.assertEqual(curriculum.summarize(values,1.)[0],{0})
        bad = (*values[:-1],np.array([0.,0.,np.nan]))
        with self.assertRaises(ValueError):
            curriculum.summarize(bad,0.)

    def test_development_losses_take_precedence(self):
        trials = [dict(arm=a,margin=m,lost=1,pairs=11,correct=98,loss=1.)
                  for a in train.ARMS for m in train.GRID]
        trials[-1].update(lost=0,pairs=1,correct=40,loss=10.)
        self.assertEqual(train.best(trials),trials[-1])
        with self.assertRaises(ValueError):
            train.best(trials[:-1])

    def test_vocabulary_is_a_required_dependency(self):
        with tempfile.TemporaryDirectory() as tmp:
            filename = Path(tmp)/"fit.json"
            def reject(p):
                if p.name=="vocab.json":
                    raise ValueError("Changed vocabulary")
                return "0"*64
            with patch.object(runtime,"digest",side_effect=reject),patch.object(runtime,"FIT",filename):
                filename.write_text("{}")
                with self.assertRaisesRegex(ValueError,"vocabulary"):
                    runtime.identity()


if __name__=="__main__":
    unittest.main()
