"""Fail closed on incomplete or inconsistent Nano 1.8 evaluations."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))

from evals import nano18 as metric,nano18_collect as collect,nano18_worker as worker


class EvaluationTests(unittest.TestCase):
    def test_retention_counts(self):
        metric.validate_counts({"total":10})
        valid = dict(total=12,affected=6,changed=5,wins=1,losses=2)
        metric.validate_counts(valid)
        for changes in (dict(losses=-1),dict(total=4),dict(changed=1),
                        dict(affected=True),dict(wins=12)):
            with self.assertRaises(ValueError):
                metric.validate_counts({**valid,**changes})
        del valid["losses"]
        with self.assertRaises(ValueError):
            metric.validate_counts(valid)

    def test_criteria_are_conjunctive(self):
        result = dict(paired=dict(wins=11,losses=1,improved_categories=2,p=.049))
        self.assertTrue(metric.passes(result,10))
        for change in (dict(losses=2),dict(improved_categories=1),dict(p=.05)):
            self.assertFalse(metric.passes(dict(paired={**result["paired"],**change}),10))

    def test_mismatched_or_overwritten_fallback(self):
        row = dict(id="z",route="parent",prompt_tokens=4)
        parent = dict(id="z",prompt_tokens=4,finish_reason="stop",answer="x",generation_tokens=2)
        metric.match(row,parent,cached=True)
        metric.match(row,parent,cached=False)
        with self.assertRaises(ValueError):
            metric.match(row,parent,cached=True)
        with self.assertRaises(ValueError):
            metric.match(row,{**parent,"answer":"xx"},cached=False)
        with self.assertRaises(ValueError):
            metric.match(row,{**parent,"prompt_tokens":5},cached=False)

    def test_first_responses_exclude_labels_and_reject_incomplete_arms(self):
        cases = [dict(id="task",prompt="input",expected="secret")]
        pin = dict(mlx="fixture")
        row = dict(id="task",prompt_tokens=4,finish_reason="stop",route="language",
                   answer="x",generation_tokens=2)
        arms = [dict(model=key,mode=mode,cases=[row.copy()],mlx="fixture",provenance=pin)
                for key,mode in zip(worker.KEYS,("language","integrated"),strict=True)]
        record = dict(packet=collect.protocol(cases),arms=arms)
        self.assertEqual(collect.validate(record,"holdout",cases,pin),arms)
        for key,value in (("id","wrong"),("route","parent"),("expected","secret"),("passed",True)):
            bad = deepcopy(record)
            bad["arms"][0]["cases"][0][key] = value
            with self.assertRaises(ValueError):
                collect.validate(bad,"holdout",cases,pin)
        arms.pop()
        with self.assertRaises(ValueError):
            collect.validate(record,"holdout",cases,pin)
