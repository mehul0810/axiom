"""Offline, synthetic checks for historical losses and immutable first responses."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evals import nano37_reading as reader
from evals.nano37_reading import BASE, KEY, MODELS, PAIR, controls
import test_nano36_reading as fixtures


class Reading37(unittest.TestCase):
    def test_gains_cannot_hide_previous_abstention_losses(self):
        extra = [(str(i),"unknown" if i%2 else "blue") for i in range(80)]
        before = [dict(answer=a) for _,a in extra]
        after = deepcopy(before)
        before[0]["answer"] = before[1]["answer"] = "red"
        after[2]["answer"] = after[3]["answer"] = "red"
        arms = {BASE:before,KEY:after}
        result = reader.abstention(extra,arms,PAIR)
        self.assertEqual(result["results"][BASE],result["results"][KEY])
        for name in ("answerable","unknown","both"):
            self.assertEqual(result["changes"][name]["lost_indices"],[2])
            self.assertEqual(result["changes"][name]["gains"],1)
        self.assertRaises(ValueError,reader.abstention,extra,arms)
        self.assertRaises(ValueError,reader.abstention,extra[::-1],arms,PAIR)
        self.assertRaises(ValueError,reader.slots,{BASE:[],reader.old.BASE:[]})

    def test_crossover_interval_keeps_all_four_panels_paired(self):
        self.assertEqual(reader.PREVIOUS,1048)
        for offset in (0,160,320,480):
            values = [0]*1048
            values[offset],values[offset+80] = 1,-1
            self.assertEqual(reader.interval(values),[0.,0.])
        self.assertRaises(ValueError,reader.interval,[0]*888)

    def test_missing_history_cannot_trigger_inference(self):
        groups,_,prompts,_,_ = fixtures.historical_inputs()
        rows = groups.pop("primary35")+groups.pop("crossover35")
        current = dict(candidate=BASE,models={BASE:dict(weights="sealed")})
        runs = dict(reading="a"*64,phrasing="b"*64)
        with (TemporaryDirectory() as folder,
              patch.object(reader.old.controls,"RUN",Path(folder)),
              patch.object(reader.old,"identity",return_value=current),
              patch.object(reader.archive_reader,"control_inputs",return_value=(rows,groups,prompts,{},{})),
              patch.object(controls,"previous",return_value=dict(current,runs=runs)),
              patch.object(controls.subprocess,"run") as worker):
            self.assertRaises(FileNotFoundError,reader.archive)
            runs["reading"] = None
            self.assertRaisesRegex(ValueError,"answer seals",reader.archive)
            worker.assert_not_called()

    def test_full_reading_and_recount(self):
        fresh,extra = controls.questions()
        with patch.multiple(fixtures,r=reader,BASE=BASE):
            groups,history,prompts,past,prior = fixtures.historical_inputs()
        previous = reader.old.controls.questions()[1]
        earlier = [dict(answer=a,stopped=True,generation_tokens=2) for _,a in previous]
        prior["abstention"] = dict(results={BASE:dict(total=40,answerable=40,unknown=40,both=40)})
        current = dict(models={k:dict(weights=k,parent="shared") for k in MODELS})
        rows = fixtures.answers(fresh)+[dict(answer=a,stopped=True,generation_tokens=2) for _,a in extra]
        peers = {k:deepcopy(rows) for k in MODELS if k != KEY}
        for k in reader.PEERS:
            for row in peers[k][:160]:
                row.pop("original")
        changed = deepcopy(past)
        for i in (0,80,160,320,480,1048):
            changed[i]["answer"] = ""
        changed[1]["original"]["scores"] = [-4.]*4
        changed[240]["spaced"]["scores"] = [-4.]*4
        outputs = {320:rows+deepcopy(earlier),1128:changed}
        outputs[320][240]["answer"] = "unknown"
        outputs[320][319]["answer"] = "invented"

        def generate(cmd, *, input, **kwargs):
            packet = json.loads(input)
            controls.worker.check(KEY,packet,32)
            self.assertEqual(cmd[-2:],[KEY,"32"])
            self.assertNotIn("expected",packet[0])
            if len(packet) == 320:
                self.assertEqual(packet[240:],[dict(prompt=q) for q,_ in previous])
            else:
                self.assertEqual(packet[-80:],[dict(prompt=q) for q in prompts])
            arm = [dict(v,index=i) for i,v in enumerate(outputs[len(packet)],1)]
            return SimpleNamespace(stdout=json.dumps(dict(model=KEY,identity=current["models"][KEY],rows=arm)))

        archive = (groups,history,prompts,past,prior,previous,earlier)
        with (TemporaryDirectory() as name, redirect_stdout(StringIO()),
              patch.multiple(reader,FIRST=Path(name)/"first",REPORT=Path(name)/"report"),
              patch.object(reader,"identity",return_value=current),
              patch.object(reader,"archive",return_value=archive),
              patch.object(controls,"controls",side_effect=lambda:deepcopy(peers)),
              patch.object(controls,"RUN",Path(name)/"worker"),
              patch.object(controls.subprocess,"run",side_effect=generate) as worker):
            self.assertRaises(FileNotFoundError,reader.run)
            result = reader.run(True)
            self.assertEqual(result["abstention"]["results"][KEY]["both"],40)
            old = result["previous_abstention"]
            self.assertEqual(old["changes"]["both"]["lost_indices"],[1,40])
            self.assertEqual(set(old["results"]),set(PAIR))
            self.assertEqual(result["lost"]["primary36_original_ranked"],1)
            self.assertEqual(result["lost"]["primary36_ranked"],0)
            self.assertEqual(result["retained"]["changes"]["exact"]["losses"],5)
            self.assertEqual(result["retained"]["changes"]["ranked"]["losses"],1)
            self.assertEqual(result["lost"]["phrasing"],1)
            for name,_ in reader.CROSSOVERS:
                self.assertEqual(result["lost"][name+"_exact"],1)
            self.assertEqual(result,reader.run())
            self.assertRaises(FileExistsError,reader.run,True)
            first = json.loads(reader.FIRST.read_text())
            first["runs"]["history"] = None
            self.assertRaises(ValueError,reader.collect_candidate,current,history,prompts,first)
            (controls.RUN/("history-"+KEY+".json")).write_text("{}")
            self.assertRaisesRegex(ValueError,"digest",reader.run)
            self.assertEqual(worker.call_count,2)


if __name__ == "__main__":
    unittest.main()
