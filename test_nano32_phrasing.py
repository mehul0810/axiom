"""Post-hoc reading diagnostics must hold content fixed and count paired outcomes."""
import unittest
from unittest.mock import patch

import numpy as np
from evals import nano32_phrasing as experiment, nano32_confirm_activity as activity
from model.nano.tokenizer import ASSISTANT


class Framing(unittest.TestCase):
    def test_same_question_passage_and_order(self):
        rows = experiment.blind.rows()
        prompts = experiment.prompts(rows)
        questions = [entry[i] for entry in experiment.blind.pairs() for i in (2,5)]
        for row,q,prompt in zip(rows,questions,prompts,strict=True):
            self.assertEqual(prompt.count(q),1)
            self.assertEqual(prompt.count(row["passage"]),1)
            self.assertEqual(prompt.index(q)<prompt.index(row["passage"]),row["style"]=="question_first")
        rows[1]["prompt"] = rows[0]["prompt"]
        with self.assertRaises(ValueError):
            experiment.prompts(rows)

    def test_no_net_change_can_mask_different_pairs(self):
        rows = [{"expected":v} for v in ("a","b","c","d")]
        result = experiment.changes(rows,["a","b","x","x"],[" a ","x","x","d"])
        self.assertEqual((result["gains"],result["losses"]),(1,1))
        self.assertEqual((result["original_pairs"],result["familiar_pairs"]),(1,0))
        with self.assertRaises(ValueError):
            experiment.changes(rows,["a"],["b"])

    def test_measure_support_without_a_gpu(self):
        from types import SimpleNamespace as Record
        scores = np.array([6.,7.,8.,9.])
        update = Record(features=lambda *args:(None,None,scores))
        net = Record(update=Record(_support=None),base=Record(base=Record(embed=Record(weight=None))))
        entries = [(i,[256,258,66,ASSISTANT]) for i in range(4)]
        planner = Record(before_load=lambda:None)
        with patch.dict("sys.modules",{"model.nano32.network":Record(LIMIT=256,Update=update)}), \
                patch.object(activity.conservative,"qualified",return_value=np.array([True,True,False,True])):
            self.assertEqual(activity.coverage(np,net,planner,entries),
                             (dict(total=4,proposed=3,active=2),{1,3}))
            scores[1] = np.nan
            with self.assertRaises(ValueError):
                activity.coverage(np,net,planner,entries)
            with self.assertRaises(ValueError):
                activity.coverage(np,net,planner,[(0,[256,258])])
