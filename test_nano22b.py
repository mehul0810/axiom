"""Synthetic controls for the 2.2 evaluation and retention decision."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from evals import nano22b as review
from evals import nano22b_collect as collect
from model.nano22 import balanced_runtime as trial


class Inheritance(unittest.TestCase):
    def test_preview_rejects_budget_before_loading(self):
        import contextlib
        import io
        from model.nano22 import __main__ as preview
        with patch.object(trial, "load") as load, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                preview.main(["--max-tokens", "385", "hello"])
            with self.assertRaises(ValueError):
                preview.main([" "])
            load.assert_not_called()

    def test_specialist_cannot_displace_other_routes(self):
        net = trial.Decoder(None, None, {})
        with patch.object(trial.phrases, "predict", return_value="new") as predict:
            for route in ("instruction", "program", "fallback"):
                choice = (route, "old")
                with patch.object(trial.runtime.Decoder, "decide", return_value=choice):
                    self.assertEqual(net.decide("example"), choice)
            predict.assert_not_called()
            with patch.object(trial.runtime.Decoder, "decide", return_value=("header","declaration")):
                self.assertEqual(net.decide("example"), ("program","new"))
                predict.return_value = None
                self.assertEqual(net.decide("example"), ("header","declaration"))

    def test_fallback_must_be_the_same_answer(self):
        r = dict(id="a", prompt_tokens=7, generation_tokens=9, route="fallback",
                 finish_reason="stop", answer="before")
        collect.validate_routes([r], [r])
        for change in (dict(answer="new"), dict(route="phrases"), dict(id="b"), dict(generation_tokens=7)):
            with self.assertRaises(ValueError):
                collect.validate_routes([r], [dict(r, **change)])
        collect.validate_routes([dict(r, route="header")], [dict(r, route="phrases", answer="new")])

    def test_unrecognized_or_integrated_control_is_not_a_model(self):
        for name in ("repeat", "parent", "raw", "../"):
            with self.assertRaises(ValueError):
                trial.load(arm=name)


class Gate(unittest.TestCase):
    def setUp(self):
        self.record = {}
        for k,n in review.grades.SIZES.items():
            counts = {name: (n if name in (review.KEY,review.RAW) else 0) for name in review.MODELS}
            self.record[k] = dict(total=n, counts=counts, complete={m:v//2 for m,v in counts.items()},
                                  suites={m:dict(instruction=v//2,implementation=v//2) for m,v in counts.items()},
                                  versus_parent={m:dict(losses=0) for m in counts})
        self.protected = dict(
            integrated={k:dict(total=n,rerun=0,gains=0,losses=0) for k,n in review.retention.SIZES.items()},
            retention={arm:{k:dict(before=n,after=n,losses=0,gains=0)
                            for k,n in review.retention.pilot.BASELINE.items()} for arm in ("repeat","balanced")})

    def eligible(self):
        extra = {mode:{k:dict(losses=0) for k in keys} for mode,keys in review.prior.SIZES.items()}
        return review.decision(self.record,self.protected,extra)["eligible_for_confirmation"]

    def test_rephrasing_loss_also_blocks_confirmation(self):
        extra = {mode:{k:dict(losses=int(k=="changed" and mode=="integrated")) for k in keys}
                 for mode,keys in review.prior.SIZES.items()}
        self.assertFalse(review.decision(self.record,self.protected,extra)["eligible_for_confirmation"])

    def test_one_old_loss_outweighs_a_net_gain(self):
        self.assertTrue(self.eligible())
        row = self.protected["retention"]["balanced"]["familiar"]
        row.update(losses=1, gains=2, after=row["before"]+1)
        self.assertFalse(self.eligible())
        row["losses"] = 0
        with self.assertRaises(ValueError):
            self.eligible()

    def test_both_views_must_pass(self):
        for arm in (review.KEY,review.RAW):
            row = self.record["pilot"]["versus_parent"][arm]
            row["losses"] = 1
            self.assertFalse(self.eligible())
            row["losses"] = 0
        self.record["blind"]["complete"][collect.REPEAT] = 20
        self.assertFalse(self.eligible())

    def test_reject_changed_retention_before_recount(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"pin.json"
            path.write_text(json.dumps(dict(files={"retention.json":"original"})))
            with patch.object(review,"PIN",path), patch.object(review,"evidence",return_value={"retention.json":"drift"}):
                with self.assertRaisesRegex(ValueError,"Changed"):
                    review.verify()

    def test_public_order_is_latest_two_integrated_models_then_raw_qwen(self):
        self.record["holdout"]["counts"].update({collect.PARENT:2, review.KEY:3, collect.controls.QWEN:4})
        table = review.comparison(self.record)
        self.assertIn("Nano 2.1 | Nano 2.2 | Raw Qwen3.5-4B", table)
        self.assertIn("Four suites | 2/57 | 3/57 | 4/57", table)
