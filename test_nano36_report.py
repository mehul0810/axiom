"""A single historical loss must block adoption even if every new aggregate rises."""
from copy import deepcopy
import unittest

from evals import nano36_report as report
from evals.nano36_report import BASE, KEY, MODELS, PAIR
import test_nano35_report as earlier


def fixture():
    rename = dict(zip(report.protocol.PAIRED,PAIR,strict=True))
    def remap(item):
        if isinstance(item,dict):
            return {rename.get(k,k):remap(v) for k,v in item.items()}
        return item

    words,tasks,replay,programs = map(remap,earlier.example())
    words["previous_both34"] = deepcopy(words["previous_both"])
    for field in report.reading.REFERENCE:
        words["history"][field] = deepcopy(words["history"]["primary34"])
    words["retained"] = dict(words["retained"],results={
        k:dict(v,total=888) for k,v in words["retained"]["results"].items()})
    lost = {name+"_"+m:0 for name in [*words["history"],*(k for k,_ in report.reading.CROSSOVERS)]
            for m in ("exact","ranked")}
    words["lost"] = dict(lost,phrasing=0)
    extra = [(str(i),"blue" if i%2==0 else "unknown") for i in range(80)]
    arms = {k:[dict(answer=a if k==KEY else "") for _,a in extra] for k in MODELS}
    words["abstention"] = report.reading.abstention(extra,arms)
    keys = ("article","correct","without","pairs","missing","direct","join")
    dev = dict(scores={k:dict.fromkeys(keys,1) for k in PAIR},
               changes={k:dict(gains=0,losses=0) for k in keys})
    return (words, dict(exercises=tasks,replay=replay), dev,
            dict(composition=programs,predicate=deepcopy(programs)))


class Decision(unittest.TestCase):
    def test_inconsistent_aggregate_can_hide_losses(self):
        args = fixture()
        scores = args[1]["replay"]["scores"]
        for row in (scores["public"], scores["categories"]["ifeval"]):
            row["counts"][BASE] = row["counts"][KEY] = 1
        scores["categories"]["ifeval"]["raw"].update(gains=1,losses=1)
        self.assertRaisesRegex(ValueError,"public transitions",report.summary,*args)
        args = fixture()
        args[1]["exercises"]["scores"]["both"]["raw"]["losses"] = 1
        self.assertRaisesRegex(ValueError,"Python transitions",report.summary,*args)
        args = fixture()
        args[0]["fresh"]["results"][KEY]["passage"]["ci95_pp"] = [800,-10]
        self.assertRaisesRegex(ValueError,"passage interval",report.summary,*args)

    def test_correct_columns_and_individual_losses(self):
        args = fixture()
        result = report.summary(*args)
        self.assertTrue(result["eligible"])
        self.assertEqual(set(result["matrix"]),set(MODELS))
        self.assertEqual(set(result["repeated"]),{BASE,KEY,"gains","losses"})
        args[2]["changes"]["missing"].update(gains=1,losses=1)
        self.assertFalse(report.summary(*args)["checks"]["no_losses"])

    def test_cannot_hide_a_retention_or_composition_failure(self):
        args = fixture()
        args[0]["lost"].pop("primary35_ranked")
        self.assertRaises(ValueError,report.summary,*args)
        args = fixture()
        score = args[3]["composition"]["scores"]["both"]
        score["gains"] = score["counts"][KEY] = 0
        self.assertFalse(report.summary(*args)["eligible"])
        args[3]["predicate"]["positive_controls"] = 0
        self.assertRaises(ValueError,report.summary,*args)

    def test_abstention_requires_answerability(self):
        args = fixture()
        group = args[0]["abstention"]
        group["results"][KEY]["answerable"] = 0
        self.assertRaises(ValueError,report.summary,*args)
        group["results"][KEY]["both"] = 0
        for field in ("both","answerable"):
            group["changes"][field]["gains"] = 0
        self.assertFalse(report.summary(*args)["checks"]["abstention"])
