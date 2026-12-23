from collections import defaultdict
import unittest
from data24 import pairs
from tokenizer import ASSISTANT,EOS
from train24 import paired_tensors

class PairTest(unittest.TestCase):
    def test_time_budget_alone_cannot_distinguish_answers(self):
        seen=set()
        groups=defaultdict(list)
        for split,row in pairs():
            key=row['short_minutes'],row['long_minutes'],row['available_minutes']
            self.assertNotIn(key,seen)
            seen.add(key)
            groups[(split,row['group'])].append(row)
            self.assertLessEqual(row['short_minutes'],row['available_minutes'])
            self.assertEqual(row['selected'],int(row['long_minutes']<=row['available_minutes']))
        for first,second in groups.values():
            self.assertEqual(first['available_minutes'],second['available_minutes'])
            self.assertEqual({first['selected'],second['selected']},{0,1})

    def test_counterfactual_scores_only_the_answer(self):
        row=next(pairs())[1]
        x,w,has_negative=paired_tensors(row)
        start=row['start']
        self.assertEqual(has_negative.item(),1)
        self.assertEqual(x[0,:start].tolist(),x[1,:start].tolist())
        self.assertEqual(x[0,start-1].item(),ASSISTANT)
        self.assertEqual(w[:,:start].sum().item(),0)
        for i,ids in enumerate((row['ids'],row['alternate'])):
            self.assertEqual(x[i,len(ids)-1].item(),EOS)
            self.assertEqual(w[i].sum().item(),len(ids)-start)
