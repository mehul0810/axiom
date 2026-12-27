"""Check matched crossover statistics, old boundaries and answer seals using CPU fixtures."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evals import nano33_reading as study
from evals.nano33_reading import BASE, KEY, blind, flatten, prior, reading, scores
from test_nano32_reading import responses, packet


def fixture():
    groups = {name: [dict(row, prompt=name + row["prompt"]) for row in packet(n)]
              for name, n, _ in study.HISTORY}
    stamp = dict(candidate=KEY, weights="three", parent="two", base=dict(weights="two", parent="one"),
                 context=2048, cap=32, decoding="greedy")
    stamp["peers"] = {key:dict(context=2048,max_tokens=32,decoding="greedy")
                      for key in study.worker.PEERS}
    return groups, stamp


def historical_report(groups, archive):
    old = dict(identity={}, history={})
    start = 0
    for name, size, alt in study.HISTORY:
        for field, convention in ((name, "spaced" if alt else "original"), (alt, "original")):
            if field is None:
                continue
            rows = flatten(archive[start:start+size], convention)
            stats = dict(results={reading.KEY: scores.report(groups[name], rows)})
            if name == "confirm32":
                old["fresh" if field == name else "original_boundary"] = stats
            else:
                old["history"][field] = stats
        start += size
    return old


class CrossedReading(unittest.TestCase):
    def test_packet_pairing_and_generation_boundary(self):
        rows = blind.rows()
        groups, _ = fixture()
        prompts = [f"diagnostic {i}" for i in range(80)]
        study.check_rows(rows, groups, prompts)
        for change in (dict(style=rows[0]["style"]),dict(expected="bad"),dict(prompt=rows[0]["prompt"])):
            wrong = list(rows)
            wrong[80] = dict(rows[80], **change)
            self.assertRaises(ValueError, study.check_rows, wrong, groups, prompts)
        self.assertRaises(ValueError, study.check_rows, rows, groups, [rows[5]["prompt"]]+prompts[1:])
        self.assertRaises(ValueError, study.reader.run, KEY, rows)
        self.assertRaises(ValueError, study.reader.run, BASE, rows)
        self.assertRaises(ValueError, study.reader.run, "old", study.study.unlabeled(rows))

    def test_different_peer_prefix_is_not_comparable(self):
        _,stamp = fixture()
        key = next(iter(study.worker.PEERS))
        arm = dict(model=key,identity=dict(stamp["peers"][key],choice_prefix="unexpected"))
        with patch.object(study.study,"validate"):
            self.assertRaisesRegex(ValueError,"peer protocol",study.validate,key,arm,2,stamp)

    def test_nano_identity_stop_and_order(self):
        _, stamp = fixture()
        arm = dict(model=KEY, identity=dict(weights="three", parent="two"), rows=responses(2, True, True, True))
        study.validate(KEY, arm, 2, stamp)
        for wrong in (dict(model=BASE), dict(identity=stamp["base"]), dict(rows=arm["rows"][::-1])):
            self.assertRaises(ValueError, study.validate, KEY, dict(arm, **wrong), 2, stamp)
        for wrong in (dict(answer=3), dict(stopped=False), dict(generation_tokens=33), dict(index=True)):
            bad = deepcopy(arm)
            bad["rows"][0].update(wrong)
            self.assertRaises(ValueError, study.validate, KEY, bad, 2, stamp)

    def test_require_same_question_in_both_styles(self):
        rows = blind.rows()
        baseline = flatten(responses(160, True, True, True), "spaced")
        for row,response in zip(rows,baseline,strict=True):
            response["answer"] = row["expected"]
        candidate = deepcopy(baseline)
        # Losing both framings of one question counts once. Losing the crossover
        # for the other question in its story costs the other question too.
        for i in (0,80,81):
            candidate[i]["answer"] = ""
        styles,both = study.by_style(rows, {BASE:baseline, KEY:candidate})
        self.assertEqual(both["results"][KEY]["exact"],dict(correct=78,both=39))
        self.assertEqual(both["changes"]["exact"]["lost_indices"],[1,2])
        self.assertEqual(both["changes"]["exact"]["pairs"]["losses"],1)
        self.assertEqual(both["changes"]["exact"]["ci95_pp"],scores.paired_interval([-1,-1]+[0]*78))
        self.assertEqual(styles[rows[0]["style"]]["results"][KEY]["exact"]["correct"],79)
        self.assertEqual(styles[rows[80]["style"]]["results"][KEY]["exact"]["correct"],78)

    def test_full_synthetic_collection_replay_and_recount(self):
        rows = blind.rows()
        groups, stamp = fixture()
        archive = responses(408, True, True, False)
        old = historical_report(groups, archive)
        history = groups["confirm32"] + prior.historical_rows(groups)
        prompts = [f"diagnostic {i}" for i in range(80)]

        def invoke(key, packet):
            extra = [dict(prompt=v) for v in prompts] if key==KEY else []
            expected = rows+history if key==KEY else rows
            self.assertEqual(packet,study.study.unlabeled(expected)+extra)
            if key==KEY:
                return dict(model=key, identity=dict(weights="three",parent="two"),
                            rows=responses(648,False,False,True))
            answers = responses(160,True,True,True)
            if key==BASE:
                return dict(model=key,identity=stamp["base"],rows=answers)
            return dict(model=key,identity=dict(context=2048,max_tokens=32,decoding="greedy"),
                        rows=flatten(answers,"spaced"))

        def process(cmd, *, input, **kwargs):
            return SimpleNamespace(stdout=json.dumps(invoke(cmd[-1],json.loads(input))))

        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            root = Path(tmp)
            path = root/"familiar.json"
            data = dict(inputs=dict(files={},prompts="id"),answers={BASE:[r["expected"] for r in groups["confirm32"]]})
            path.write_text(json.dumps(data))
            control = dict(**data["inputs"],scores={BASE:dict(familiar=80,familiar_pairs=40)},
                           responses=study.digest(path))
            with (patch.multiple(study,FIRST=root/"first.json",REPORT=root/"result.json",RUN=root/"reading"),
                  patch.object(study,"inputs",return_value=(rows,groups,prompts,stamp,old,control)),
                  patch.object(study.familiar,"PRIVATE",path),
                  patch.object(prior,"collect_arm",return_value=("hash",dict(rows=archive))) as previous,
                  patch.object(study.subprocess,"run",side_effect=process) as nano,
                  patch.object(study.study,"invoke",side_effect=invoke) as peers,
                  patch.object(study.study,"validate")):
                self.assertRaises(FileNotFoundError,study.run)
                result = study.run(collect=True)
                previous.assert_called_once_with(BASE,history,old["identity"],old)
                self.assertEqual(result["retained"]["changes"]["exact"]["losses"],408)
                self.assertEqual(result["retained"]["changes"]["ranked"]["losses"],288)
                self.assertEqual(result["retained"]["changes"]["ranked"]["gains"],120)
                self.assertEqual(result["history"]["confirm32_original"]["changes"]["ranked"]["gains"],80)
                self.assertEqual(result["phrasing"]["changes"]["exact"]["losses"],80)
                self.assertEqual(result["phrasing"]["changes"]["exact"]["pairs"]["losses"],40)
                self.assertEqual(set(result["fresh"]["results"]),set(study.MODELS))
                self.assertEqual(result["first"],study.digest(study.FIRST))
                self.assertEqual(study.run(),result)
                self.assertRaises(FileExistsError,study.run,True)
                (study.RUN / (KEY+".json")).write_text("{}")
                self.assertRaisesRegex(ValueError,"digest",study.run)
                self.assertEqual(nano.call_count,2)
                self.assertEqual(peers.call_count,3)


if __name__ == "__main__":
    unittest.main()
