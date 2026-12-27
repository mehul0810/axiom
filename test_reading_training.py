"""Synthetic reading contrasts and objective checks without model weights or MLX."""
import math
import unittest
from unittest.mock import patch

import numpy as np

from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER
from model.nano_lab import reading_fit, reading_pairs


def turns(text="Ada chose A+B. Jo chose Evergreen.", first="A+B", second="Evergreen"):
    return [("toy", text+"\nWhat did Ada choose?", first),
            ("toy", text+"\nWhat did Jo choose?", second)]


def sequence(question,answer):
    return np.array([BOS, USER, *question.encode(), ASSISTANT, *answer.encode(), EOS],
                    dtype=np.int32)


class ReadingPairsTest(unittest.TestCase):
    def test_only_unambiguous_shared_whole_spans(self):
        a,b = turns()
        self.assertTrue(reading_pairs.eligible(a,b))  # A+B must be matched literally.
        for name,pair in {
            "other source": (a,("other",b[1],b[2])),
            "same question": (a,(b[0],a[1].replace("What did","WHAT  did"),b[2])),
            "same answer": (a,(b[0],b[1],a[2])),
            "unknown": turns("Ada chose UnKnOwN. Jo chose Evergreen.","UnKnOwN"),
            "empty": turns(first=""),
            "missing": turns(first="Maple"),
            "substring": turns(second="Ever"),
            "overlap": turns("Ada chose New York. Jo stayed.","New York","York"),
            "repeated in text": turns("A+B, Evergreen and Evergreen."),
            "repeated in question": (a,(b[0],b[1]+" a+b",b[2])),
            "different shared lines": turns("Ada chose A+B.\nJo chose Evergreen."),
            "different passages": (a,(b[0],"Elsewhere. "+b[1],b[2])),
        }.items():
            with self.subTest(name=name):
                self.assertEqual(list(reading_pairs.contrasts(pair)),[])

    def test_never_repair_interleaved_or_repeated_turns(self):
        a,b = turns()
        c,d = turns("Ada chose Gold. Jo chose Silver.","Gold","Silver")
        self.assertEqual(list(reading_pairs.contrasts([a,c,b,d])),[])
        with self.assertRaises(ValueError):
            list(reading_pairs.contrasts([a,b,c]))
        repeat = (a[0],a[1].replace("What did","WHAT  did"),a[2])
        other = (b[0],b[1].replace("What did Jo choose?","Which option did Jo select?"),b[2])
        with self.assertRaisesRegex(ValueError,"Repeated training question"):
            list(reading_pairs.contrasts([a,b,c,d,repeat,other]))

    def test_positive_then_foil_order_and_next_token_masks(self):
        a,b = turns()
        c,d = turns("Ada chose Gold. Jo chose Silver.","Gold","Silver")
        groups = list(reading_pairs.contrasts([a,b,c,d]))
        expected = [(a[1],"A+B"),(a[1],"Evergreen"),(b[1],"Evergreen"),(b[1],"A+B"),
                    (c[1],"Gold"),(c[1],"Silver"),(d[1],"Silver"),(d[1],"Gold")]
        self.assertEqual(groups,[("toy",expected[:4]),("toy",expected[4:])])
        with patch.object(reading_pairs,"encode_pairs",lambda tok,rows: (sequence(*r) for r in rows)):
            encoded = reading_pairs.encode(None,groups)
        x,pos,target,valid = reading_pairs.batch(encoded)
        self.assertEqual(pos.shape,(8,16))  # Longest answer plus EOS crosses 8 labels.
        self.assertEqual(pos.dtype,np.int32)
        self.assertEqual(valid.dtype,np.float32)
        for i,(question,answer) in enumerate(expected):
            ids = sequence(question,answer)
            labels = [*answer.encode(),EOS]
            n = len(labels)
            np.testing.assert_array_equal(x[i,:len(ids)],ids)
            np.testing.assert_array_equal(valid[i],np.arange(16)<n)
            np.testing.assert_array_equal(pos[i,:n],np.arange(len(ids)-n-1,len(ids)-1))
            np.testing.assert_array_equal(target[i,:n],labels)
            np.testing.assert_array_equal(pos[i,n:],0)
        self.assertEqual(valid[::2].sum(),valid[1::2].sum())

    def test_reject_incomplete_or_oversized_encodings(self):
        groups = list(reading_pairs.contrasts(turns()))
        for lengths in ([10]*3,[10]*5,[10,10,2049,10]):
            with self.subTest(lengths=lengths), patch.object(
                    reading_pairs,"encode_pairs",return_value=[range(n) for n in lengths]):
                with self.assertRaisesRegex(ValueError,"Incomplete training examples"):
                    reading_pairs.encode(None,groups)

    def test_malformed_answer_even_on_a_foil(self):
        good = sequence("Question","Answer")
        with self.assertRaisesRegex(ValueError,"Incomplete contrast"):
            reading_pairs.batch([[good]*3])
        for broken in (sequence("Q",""),good[:-1],np.append(good,EOS),
                       np.concatenate([good,good[1:]]),np.insert(good,-1,ASSISTANT)):
            with self.subTest(tokens=broken.tolist()), self.assertRaises(ValueError):
                reading_pairs.batch([[good,broken,good,good]])


class ReadingLossTest(unittest.TestCase):
    def test_token_weighting_and_complete_answer_ranking(self):
        target = np.array([[10,11,EOS,0],[12,EOS,0,0],[12,EOS,0,0],[10,11,EOS,0]])
        valid = (target!=0).astype(np.float32)
        nll = np.array([[1.,2.,3.,900.],[4.,8.,900.,900.],
                        [5.,7.,900.,900.],[2.,6.,9.,900.]])
        token,ranking = reading_fit.loss_terms(np,nll,target,valid)
        self.assertAlmostEqual(token,(1+2+3+5+7)/5)
        expected = (math.log1p(math.exp(1.5-4))+math.log1p(math.exp(5-4)))/2
        self.assertAlmostEqual(ranking,expected)
        nll[target==EOS] += 10
        nll[valid==0] += 1000
        changed_token,changed_rank = reading_fit.loss_terms(np,nll,target,valid)
        self.assertAlmostEqual(changed_token,token+20/5)
        self.assertAlmostEqual(changed_rank,ranking)


if __name__=="__main__":
    unittest.main()
