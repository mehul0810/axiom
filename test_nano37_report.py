"""No historical gain may conceal an individual loss, even on prior matched pairs."""
from copy import deepcopy
import unittest

from evals import nano37_report as r
import test_nano36_report as previous


def fixture():
    names = dict(zip(previous.PAIR,r.PAIR,strict=True))
    def translate(obj):
        if isinstance(obj,dict):
            return {names.get(k,k):translate(v) for k,v in obj.items()}
        return obj

    words,record,dev,code = map(translate,previous.fixture())
    record["replay"]["retention"]["groups"] = {
        key:dict(total=n,before=5,after=5,gains=0,losses=0,lost_ids=[])
        for key,n in (("familiar",1792),("earlier",384))}
    words["previous_both35"] = deepcopy(words["previous_both"])
    for name in r.reading.REFERENCE:
        words["history"][name] = deepcopy(words["history"]["primary35"])
    words["retained"]["results"] = {k:dict(v,total=1048) for k,v in words["retained"]["results"].items()}
    prior = deepcopy(words["abstention"])
    prior["results"] = {k:prior["results"][k] for k in r.PAIR}
    words["previous_abstention"] = prior
    for k in (*r.reading.REFERENCE,"previous_both35"):
        for metric in ("exact","ranked"):
            words["lost"][k+"_"+metric] = 0
    return words,record,dev,dict(code,conditional=deepcopy(code["composition"]))


class StudyTests(unittest.TestCase):
    def test_cold_dependency_check_includes_worker_hashes(self):
        worker = "evals/reading_worker.py"
        r.dependencies([{worker:r.digest(r.prepare.ROOT/worker)}])
        self.assertRaises(ValueError,r.dependencies,[{worker:"0"*64}])
        self.assertRaises(ValueError,r.dependencies,[{}])

    def test_totals_must_include_all_individual_and_paired_changes(self):
        args = fixture()
        row = args[1]["replay"]["retention"]["groups"]["familiar"]
        row.update(gains=1,losses=1,lost_ids=["a"])
        self.assertRaisesRegex(ValueError,"sequence totals",r.summary,*args)
        args = fixture()
        args[0]["phrasing"]["changes"]["exact"]["pairs"].update(gains=1,losses=1)
        self.assertRaises(ValueError,r.summary,*args)

    def test_coherent_five_column_comparison(self):
        result = r.summary(*fixture())
        self.assertEqual(tuple(result["matrix"]),r.MODELS)
        self.assertTrue(result["eligible"])
        self.assertIn("composition_overall",result["lost"])

    def test_historical_abstention_loss_cannot_be_hidden(self):
        args = fixture()
        previous = args[0]["previous_abstention"]
        previous["results"][r.BASE]["unknown"] = 1
        previous["results"][r.KEY].update(both=39,unknown=39)
        previous["changes"]["unknown"].update(gains=39,losses=1)
        previous["changes"]["both"]["gains"] = 39
        result = r.summary(*args)
        self.assertTrue(result["checks"]["abstention"])
        self.assertFalse(result["eligible"])
        self.assertEqual(result["lost"]["previous_abstention_unknown"],1)

    def test_unrelated_subtotals_cannot_mask_paired_program_failure(self):
        args = fixture()
        both = args[3]["conditional"]["scores"]["both"]
        both["gains"] = both["counts"][r.KEY] = 0
        self.assertFalse(r.summary(*args)["checks"]["compositions"])
        args = fixture()
        args[3]["composition"]["positive_controls"] = 0
        self.assertRaises(ValueError,r.summary,*args)

    def test_missing_panel_and_peer_swap_are_invalid(self):
        args = fixture()
        del args[0]["history"]["primary36"]
        self.assertRaises(ValueError,r.summary,*args)
        args = fixture()
        values = args[0]["fresh"]["results"]
        values["unexpected"] = values.pop(r.KEY)
        self.assertRaises(ValueError,r.summary,*args)
