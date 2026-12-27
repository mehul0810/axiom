"""Isolation, crossover retention and abstention checks with synthetic model outputs."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evals import nano36_reading as r
from evals.nano36_reading import BASE, KEY, MODELS, controls


def answers(rows):
    result = []
    for i, row in enumerate(rows):
        answer = row["expected"]
        block = dict(scores=[-1. if w == answer else -2. for w in row["choices"]],
                     rank=[1]*4, lengths=[1]*4, control=[-3.]*4)
        result.append(dict(index=i+1, answer=answer, stopped=True, generation_tokens=2,
                           spaced=block, original=deepcopy(block)))
    return result


def historical_inputs():
    groups = {}
    for name, size, _ in r.HISTORY:
        groups[name] = [dict(prompt=f"prompt {name} {i}", control=f"query {name} {i}",
                             choices=list("abcd"), expected="ab"[i%2], passage=f"past {i}",
                             style=r.STYLES[(i//2 + name.startswith("crossover"))%2]) for i in range(size)]
    history = [q for name,_,_ in r.HISTORY for q in groups[name]]
    prompts = [f"phrasing {i}" for i in range(80)]
    past = answers(history + groups["confirm32"])
    prior = dict(history={})
    for name, size, alternate in r.HISTORY:
        values = answers(groups[name])
        info = dict(results={BASE:r.scores.summarize([r.scores.predictions(q,a) for q,a in
                   zip(groups[name],r.flatten(values,"spaced"),strict=True)])})
        for field in (name, alternate):
            if field in r.REFERENCE:
                prior[r.REFERENCE[field]] = info
            elif field:
                prior["history"][field] = info
    for _, name in r.CROSSOVERS:
        prior[name] = dict(results={BASE:dict(total=80, exact=dict(correct=80,both=40),
                                              ranked=dict(correct=80,both=40))})
    prior["phrasing"] = dict(results={BASE:dict(exact=dict(correct=80,both=40))})
    return groups,history,prompts,past,prior


class Reading36(unittest.TestCase):
    def test_missing_answer_scores_cannot_be_gamed_by_always_abstaining(self):
        extra = [(str(i),"yes" if i%2 == 0 else "unknown") for i in range(80)]
        outputs = {k:[dict(answer="unknown") for _ in extra] for k in MODELS}
        outputs[KEY] = [dict(answer=a) for _,a in extra]
        block = r.abstention(extra,outputs)
        self.assertEqual(block["results"][BASE],dict(total=40,answerable=0,unknown=40,both=0))
        self.assertEqual(block["results"][KEY]["both"],40)
        self.assertEqual(block["changes"]["both"]["ci95_pp"],[100.,100.])
        outputs[KEY][3]["answer"] = "unclear"
        self.assertEqual(r.abstention(extra,outputs)["changes"]["unknown"]["lost_indices"],[2])
        self.assertRaises(ValueError,r.abstention,extra[::-1],outputs)
        outputs[KEY].pop()
        self.assertRaises(ValueError,r.abstention,extra,outputs)
        self.assertRaises(ValueError,r.slots,{KEY:[], "unrelated":[]})

    def test_crossover_interval_joins_both_wordings(self):
        for offset in (0,160,320):
            deltas = [0]*888
            deltas[offset], deltas[offset+80] = 1,-1
            self.assertEqual(r.interval(deltas),[0.,0.])
        self.assertRaises(ValueError,r.interval,[0]*728)

    def test_full_collection_then_recount(self):
        fresh, extra = controls.questions()
        groups, history, prompts, past, prior = historical_inputs()
        current = dict(models={k:dict(weights=k, parent=BASE) for k in MODELS})
        rows = answers(fresh)+[dict(index=i,answer=a,stopped=True,generation_tokens=2)
                              for i,(_,a) in enumerate(extra,161)]
        peer = {k:deepcopy(rows) for k in MODELS if k != KEY}
        for k in r.PEERS:
            for row in peer[k][:160]:
                row.pop("original")
        changed = deepcopy(past)
        for i in (0,80,160,320,888):
            changed[i]["answer"] = ""
        changed[1]["original"]["scores"] = [-4.]*4
        changed[240]["spaced"]["scores"] = [-4.]*4
        outputs = rows + changed[:888],changed[888:]

        def generate(cmd, *, input, **kwargs):
            packet = json.loads(input)
            controls.worker.check(KEY,packet,32)
            self.assertEqual(cmd[-2:], [KEY,"32"])
            values = outputs[0 if len(packet) == 1128 else 1]
            self.assertEqual(len(packet), len(values))
            arm = [dict(v,index=i) for i,v in enumerate(values,1)]
            return SimpleNamespace(stdout=json.dumps(dict(model=KEY,identity=current["models"][KEY],rows=arm)))

        with (TemporaryDirectory() as name, redirect_stdout(StringIO()),
              patch.multiple(r,FIRST=Path(name)/"first",REPORT=Path(name)/"report"),
              patch.object(r,"identity",return_value=current),
              patch.object(r,"archive",return_value=(groups,history,prompts,past,prior)),
              patch.object(controls,"controls",side_effect=lambda:deepcopy(peer)),
              patch.object(controls,"RUN",Path(name)/"worker"),
              patch.object(controls.subprocess,"run",side_effect=generate) as worker):
            self.assertRaises(FileNotFoundError,r.run)
            result = r.run(True)
            self.assertEqual(result["lost"]["primary35_original_ranked"],1)
            self.assertEqual(result["lost"]["primary35_ranked"],0)
            self.assertEqual(result["retained"]["changes"]["exact"]["losses"],4)
            self.assertEqual(result["retained"]["changes"]["ranked"]["losses"],1)
            self.assertEqual(result["lost"]["phrasing"],1)
            for field,_ in r.CROSSOVERS:
                self.assertEqual(result["lost"][field+"_exact"],1)
            self.assertEqual(result["fresh"]["results"][KEY]["passage"]["ci95_pp"],[100.,100.])
            self.assertEqual(result["both"]["results"][KEY]["exact"]["correct"],80)
            self.assertEqual(result,r.run())
            self.assertRaises(FileExistsError,r.run,True)
            first = json.loads(r.FIRST.read_text())
            first["runs"]["reading"] = None
            self.assertRaises(ValueError,r.collect_candidate,current,history,prompts,first)
            (controls.RUN/("reading-"+KEY+".json")).write_text("{}")
            self.assertRaisesRegex(ValueError,"digest",r.run)
            self.assertEqual(worker.call_count,2)


if __name__ == "__main__":
    unittest.main()
