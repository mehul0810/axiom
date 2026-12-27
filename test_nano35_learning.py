"""Nano 3.5 uses only verified training spans. Tests need no private documents or GPU."""
from copy import deepcopy
import re
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy required")
class Curriculum(unittest.TestCase):
    def test_offsets_and_genuinely_missing_answers(self):
        from model.nano35.corpus import aligned
        p = "Every spring, Rowan takes the library van to the hills."
        qa = dict(question="Who takes the library van to the hills?", is_impossible=False,
                  answers=[dict(text="Rowan", answer_start=p.index("Rowan"))])
        self.assertEqual(aligned(p, qa), (qa["question"], "Rowan"))
        for q in (dict(qa, is_impossible=True), dict(qa, answers=[]),
                  dict(qa, question="Does Rowan take the library van?"),
                  dict(qa, answers=qa["answers"]*2)):
            self.assertIsNone(aligned(p, q))
        self.assertIsNone(aligned(p+" A second Rowan was absent.", qa))
        with self.assertRaisesRegex(ValueError, "offset"):
            aligned(p, dict(qa, answers=[dict(text="Rowan", answer_start=0)]))

    def test_word_evidence_and_segmentation(self):
        from model.nano35 import features as f
        q = "Which person painted the chair?\nLou painted the chair. Kim mended a book."
        raw, ids, shape = f.words(q, {})
        self.assertEqual(len(ids), len(raw)+1)
        self.assertEqual(shape.shape, (len(ids), f.WIDTH))
        eligible = {s for i,s in enumerate(raw,1) if shape[i,0]}
        self.assertTrue({"Lou","Kim"} <= eligible)
        self.assertFalse(eligible & {"chair","the","painted","Which"})
        self.assertIsNone(f.words("x "*f.LIMIT, {}))
        self.assertEqual(f.key("Nine"), f.key("9"))

    def test_contrasts_have_distinct_prompt_and_unique_written_answer(self):
        from model.nano35.accounts import contrasts
        from model.nano35.corpus import WORDS
        rows = list(contrasts())
        self.assertEqual(len({q for _,q,_ in rows}), 6912)
        for (_,q,a), (_,r,b) in zip(rows[::2], rows[1::2], strict=True):
            self.assertNotEqual(a,b)
            self.assertEqual(WORDS.findall(q).count(a),1)
            self.assertEqual(WORDS.findall(r).count(b),1)
            # Short names can also be prefixes of a different participant.
            swap = {a:b, b:a}
            self.assertEqual(re.sub(r"\w+", lambda m: swap.get(m[0],m[0]), q), r)

    def test_vocab_is_train_only_and_masked_ids_are_hidden(self):
        from model.nano35 import batches, features as f
        p = "Fresh fruit is sold here. "*8
        data = dict(paragraphs=[p],train=[("article","Where is fresh fruit sold?","here")],
                    articles=[("article","What is the city called?","Neverseen")]*10)
        spec = f.lexicon(data)
        self.assertNotIn("neverseen",spec["vocab"])
        seq = np.arange(5,85,dtype=np.int32)
        batch = batches.masked([seq],np.random.default_rng(42))
        x, loc, y = batch
        mask = y[0]>0
        self.assertTrue(mask.any())
        np.testing.assert_array_equal(x[0,loc[0,mask]],f.MASK)
        np.testing.assert_array_equal(y[0,mask],seq[loc[0,mask]])
        for a,b in zip(batch,batches.masked([seq],np.random.default_rng(42)),strict=True):
            np.testing.assert_array_equal(a,b)

    def test_response_never_enters_prompt_and_code_labels_shift(self):
        from model.nano35 import batches, features as f
        q = "Write process(values) in Python."
        data = dict(paragraphs=[],train=[("code",q,"def process(values):\n    return []")])
        spec = f.lexicon(data)
        _, tasks, skipped = f.examples(data,spec)
        self.assertEqual(skipped,{})
        n = len(spec["vocab"])+f.OFFSET
        x, shape, cut, modes, _, y = batches.joint(tasks,n,np.random.default_rng(1))
        p, tokens = cut[0],tasks[0][-1]
        self.assertEqual(modes[0],f.WRITE)
        self.assertTrue((y[0,:p] == -1).all())
        self.assertEqual(x[0,p],f.START)
        self.assertFalse(shape[0,p:].any())
        np.testing.assert_array_equal(x[0,p+1:p+len(tokens)]-n,tokens[:-1])
        np.testing.assert_array_equal(y[0,p:p+len(tokens)],tokens)
        self.assertEqual(tokens[-1],0)

    def test_reject_missing_measurement_and_bad_schedule(self):
        from model.nano35 import runtime as r
        data = dict(counts=dict(code=12,article=31,prior=5),language=dict(books=1,article_texts=2))
        def part(n, words):
            return dict(curve=[dict(steps=i, epoch=i, loss=.5, token_targets=25*i, positions=200*i,
                                    words=words*i, rehearsal=dict(total=5)) for i in range(1,n+1)])
        fit = dict(excluded={},masked=part(1,0),joint=part(6,31),
                   article_selection={k:dict(total=128,errors=20) for k in ("initial","masked","final")})
        r.validate_curve(fit,data)
        for field in ("steps","words","positions","token_targets","loss"):
            damaged = deepcopy(fit)
            damaged["joint"]["curve"][-1][field] = float("nan")
            with self.assertRaises(ValueError):
                r.validate_curve(damaged,data)
        with self.assertRaises(ValueError):
            r.validate_curve(dict(fit,article_selection={}),data)


@unittest.skipIf(np is None, "NumPy required")
class DecoderTests(unittest.TestCase):
    def setUp(self):
        from model.nano35.decoder import Decoder
        from model.nano.tokenizer import BOS, USER, ASSISTANT, EOS
        self.prefix = [BOS, USER, 41, 42, ASSISTANT]
        self.votes = (15, 18, EOS)

        def parent(x, cache=None, only_last=False):
            return np.full((*x.shape, 280),-np.log(280),dtype=np.float32), "base"
        self.net = Decoder(parent,None,{})
        self.calls = []
        self.net.propose = lambda p, w: self.calls.append(p) or self.votes
        stub = SimpleNamespace(core=np)
        modules = patch.dict(sys.modules,{"mlx":stub, "mlx.core":np})
        modules.start()
        self.addCleanup(modules.stop)

    def test_active_proposal_is_causal_in_full_and_chunked_calls(self):
        rows = np.array([self.prefix+[10,11,12],self.prefix+[19,20,21]])
        full, _ = self.net(rows)
        self.assertEqual(self.calls,[(41,42)]*2)
        np.testing.assert_array_equal(full[0],full[1])
        np.testing.assert_array_equal(full[0,4:7].argmax(-1),self.votes)
        np.testing.assert_allclose(np.exp(full).sum(-1),1.,atol=1e-6)
        cache = None
        for i,j in ((0,3),(3,6),(6,7),(7,8)):
            event, cache = self.net(rows[:,i:j], cache, only_last=True)
            np.testing.assert_array_equal(event,full[:,j-1:j])
        self.assertEqual(len(self.calls),4)

    def test_no_partial_overrides_or_updates_to_plain_prose(self):
        from model.nano35.decoder import LIMIT
        for row in ([4,5,6],self.prefix[:2]+[48]*(LIMIT-3)+self.prefix[-1:]):
            result, _ = self.net(np.array([row]))
            self.assertTrue((result == result[0,0,0]).all())
        self.assertEqual(len(self.calls),1)
