"""Weight-free boundary checks for the Nano 2.6 experiments."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from evals import nano26 as assess, nano26_collect as collect, nano26_confirmation as confirm
from model.nano.tokenizer import BOS, EOS, Tokenizer
from model.nano26 import fit_reader, pilot, prepare, runtime, select, selector, train


class Experiment(unittest.TestCase):
    def test_confirmation_requires_literal_distinct_answers(self):
        rows = [dict(suite="instruction", form="literal", id=i, prompt=f"case {i}",
                     expected=f"value {i}", pair=i//2) for i in range(80)]
        confirm.validate_packet(rows)
        for change in (dict(suite="implementation"), dict(form="word"), dict(expected=" "),
                       dict(expected=rows[1]["expected"]), dict(id=1), dict(pair=9)):
            with self.assertRaises(ValueError):
                confirm.validate_packet([dict(rows[0], **change), *rows[1:]])

    def test_confirmation_rejects_stale_first_answers_before_sealing(self):
        with (patch.object(confirm, "identity", return_value={"protocol":"new"}),
              patch.object(confirm.public_worker, "verified",
                           return_value='{"identity":{"protocol":"other"}}')):
            with self.assertRaisesRegex(ValueError,"Different confirmation"):
                confirm.verified([], dict(first="sha", identity={"protocol":"new"}))

    def test_four_way_exclusion_and_target_budget(self):
        rows = [("story", f"Story {i} gives {a}.", a)
                for i, a in enumerate(("red", "blue", "green", "black"))]
        self.assertEqual([0], prepare.contrasts(rows, prepare.Filter(set())))
        self.assertEqual([], prepare.contrasts(rows, prepare.Filter({"blue"})))
        with self.assertRaises(ValueError):
            prepare.contrasts(rows + rows, prepare.Filter(set()))
        tok = Tokenizer()
        target = sum(len(tok.encode(a))+1 for _,q,a in rows)
        self.assertEqual(prepare.select(rows, [0], tok, n=4, targets=target), list(range(4)))
        with self.assertRaisesRegex(ValueError, "residual"):
            prepare.select(rows, [0], tok, n=4, targets=target+1)

    def test_pilot_count_excludes_bos_and_padding(self):
        record = np.asarray([BOS, 9, 11, EOS], dtype=np.uint16)
        data = pilot.pack([("prose", record)]*400, 1200)
        batches = list(pilot.batches(data, 2))
        self.assertEqual(sum(np.count_nonzero(pilot.weights.weights(b)) for b in batches), 1200)
        self.assertTrue(all(b.shape == (16,257) for b in batches))
        for bad in ([BOS,1,BOS,EOS], [BOS,9,10], [BOS,16384,EOS]):
            with self.assertRaises(ValueError):
                pilot.pack([("prose",np.asarray(bad,np.uint16))], len(bad)-1)
        with self.assertRaises(ValueError):
            pilot.pack([("x",record)], 4)

    def test_fixed_grid_rejects_missing_or_duplicate_fits(self):
        dev = dict(losses=0, pairs=0, exact=2, loss=3.)
        rows = [dict(arm=a, scale=s, dev=dev) for a in select.choices() for s in train.old.SCALES]
        rows[0]["dev"] = dict(dev, losses=1, pairs=64, exact=128, loss=0.)
        rows[-1]["dev"] = dict(dev, pairs=1)
        self.assertEqual(select.winner(rows), rows[-1])
        with self.assertRaises(ValueError):
            select.winner(rows[:-1] + [rows[0]])

    def test_selector_abstention_and_unsupported_requests(self):
        for text in ("Drivers use unknown roads.", "Status: confirmed or unknown.",
                     "The answer unknown to everyone was printed."):
            self.assertIsNone(selector._UNKNOWN.search(text))
        for text in ('If absent, use "unknown".', "Reply unknown if unclear.", "Write unknown for blanks."):
            self.assertTrue(selector._UNKNOWN.search(text))
        for text in ("What is the color?", "Sort all the names. Which one comes first?",
                     "Source: Jane met Amber after lunch. Who arrived? Return JSON.",
                     "Who wrote this function? def test(): return 2"):
            self.assertIsNone(selector.scores(text))
        self.assertIsNone(selector.propose(dict(weights=[1.],margin=0.), ("data",False,[("x",[-1])])))
        self.assertIsNone(selector.propose(dict(weights=[1.],margin=.5), ("data",True,[("x",[.5])])))
        self.assertEqual(selector.propose(dict(weights=[1.],margin=.5),
                         ("data",True,[("x",[-1])])).answer, "unknown")

    def test_selector_never_spends_twice_or_overwrites_a_literal_answer(self):
        tok = Tokenizer()
        option = selector.Evidence("Mina met Ava at the cafe.", "Mina", 1., False)
        before = ("4", True, 5, "fallback")
        cost = 5 + len(tok.encode("Mina")) + 1
        self.assertEqual(selector.apply(tok,before,option,cost-1),before)
        self.assertEqual(selector.apply(tok,before,option,cost),("Mina",True,cost,"evidence"))
        for reply in [("Ava",True,3,"fallback"), ("Nora",True,4,"grounded"), ("7",False,5,"fallback")]:
            self.assertEqual(selector.apply(tok,reply,option,100),reply)
        for choice in ("unknown", "not in the source"):
            proposal = selector.Evidence(option.source,choice,5.,False)
            self.assertEqual(selector.apply(tok,before,proposal,100),before)

    def test_calibration_protects_previous_successes(self):
        options = ("Two facts here", False, [("Two",[1.])])
        examples = [(options,("correct",True,2,"fallback"),"correct"), (options,("bad",True,2,"fallback"),"Two")]
        best, params, _ = fit_reader.calibrate(Tokenizer(), examples,[1.],[3.])
        self.assertEqual(best["losses"],0)
        self.assertEqual(best["changed"],0)
        self.assertTrue(params["margin"] >= 1)

    def test_public_integrated_replay(self):
        tok, worker = Tokenizer(), collect.worker
        case = dict(id="id",prompt="Mira called Ivan before lunch. Who called Ivan?")
        ids = worker.nano.prompt_ids(tok, case["prompt"], worker.CAP)
        def row(answer, cost=2, route="fallback"):
            return dict(id="id", prompt_tokens=len(ids), **worker.completion(answer,True,cost,route))
        policy = runtime.Decoder(None,{})
        policy.propose = Mock(return_value=None)
        arms = {worker.BASE:dict(g=[row("Jill")]),worker.KEY:dict(g=[row("Jill")])}
        collect.replay(dict(g=[case]),arms,policy)
        arms[worker.KEY]["g"][0] = row("Mira")
        with self.assertRaises(ValueError):
            collect.replay(dict(g=[case]),arms,policy)
        policy.propose.return_value = selector.Evidence("Mira called Ivan before lunch.","Mira",3.,False)
        arms[worker.KEY]["g"][0] = row("Mira",3+len(tok.encode("Mira")),"evidence")
        collect.replay(dict(g=[case]),arms,policy)
        arms[worker.KEY]["g"][0]["generation_tokens"] -= 1
        with self.assertRaises(ValueError):
            collect.replay(dict(g=[case]),arms,policy)

    def test_code_dedup_binds_hidden_tests(self):
        sample = ("implementation", {"id": "case", "probes": [3]}, "code")
        with patch.object(assess.grades, "grade", side_effect=[True,False]) as grade:
            result = assess.verdicts({"a":sample, "b":sample,
                                     "c":(sample[0],dict(sample[1],probes=[1]),"code")})
            self.assertEqual(grade.call_count, 2)
            self.assertEqual(result, dict(answers=dict(a=True,b=True,c=False),distinct=2))

    def test_rejects_foreign_checkpoint(self):
        for path in ("../model.safetensors","/fake.safetensors","model.txt"):
            with self.assertRaises(ValueError):
                runtime.weights({"checkpoint":path})

    def test_net_improvement_cannot_erase_a_lost_success(self):
        record = {name: dict(delta_pp=2, losses=0, paired=dict(delta_pp=2))
                  for name in ("integrated", "raw", "raw_vs_retained")}
        scores = dict(reading=record, broad=record, public=record, fresh=record, categories={"one":record})
        earlier = dict(total=6029, losses=0, pending=0, repaired_ids=[], inherited_lost_ids=[])
        raw = {k: dict(total=2176, losses=0) for k in (assess.PARENT, assess.OLD)}
        passed = assess.criteria(scores, earlier, raw)
        self.assertTrue(passed["integrated_pass"] and passed["standalone_pass"])
        self.assertFalse(passed["promote"])
        with self.assertRaises(ValueError):
            assess.criteria(scores, earlier, {})
        for field in ("pending","losses"):
            self.assertFalse(assess.criteria(scores,dict(earlier,**{field:1}),raw)["integrated_pass"])
        record["integrated"]["losses"] = 1
        raw[assess.PARENT]["losses"] = 1
        rejected = assess.criteria(scores, earlier, raw)
        self.assertFalse(rejected["integrated_pass"] or rejected["standalone_pass"])


if __name__ == "__main__":
    unittest.main()
