"""CPU crossover, control isolation, and full reading recount with synthetic answers."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evals import nano35_reading as study
from evals.nano35_reading import BASE, KEY, archive, blind, flatten, reader, scores
from test_nano32_reading import responses
from test_nano34_reading import fixture as previous


def fixture():
    groups, stamp, prompts = previous()
    prior = archive.blind.rows()
    groups.update(primary34=prior[:80], crossover34=prior[80:])
    stamp["candidate"] = KEY
    return groups, stamp, prompts


def historical_report(groups, answers):
    old = dict(identity={}, history={})
    start = 0
    for name, size, alt in study.HISTORY:
        for field, convention in ((name, "spaced" if alt else "original"), (alt, "original")):
            if field is None:
                continue
            block = flatten(answers[start:start+size], convention)
            stats = dict(results={BASE: scores.report(groups[name], block)})
            if field in study.REFERENCE:
                old[study.REFERENCE[field]] = stats
            else:
                old["history"][field] = stats
        start += size
    for name in ("both", "previous_both"):
        old[name] = dict(results={BASE: dict(total=80, exact=dict(correct=80, both=40),
                                             ranked=dict(correct=80, both=40))})
    old["phrasing"] = dict(results={BASE: dict(exact=dict(correct=80, both=40))})
    return old


class Reading35(unittest.TestCase):
    def test_inputs_and_unlabeled_boundary(self):
        fresh = blind.rows()
        groups, _, prompts = fixture()
        study.check_rows(fresh, groups, prompts)
        damaged = deepcopy(groups)
        damaged["primary34"][0]["passage"] = fresh[0]["passage"]
        self.assertRaises(ValueError, study.check_rows, fresh, damaged, prompts)
        self.assertRaises(ValueError, study.check_rows, fresh, groups, prompts[:-1])
        test = reader.study.unlabeled(fresh)
        all_rows = reader.study.unlabeled(fresh+study.historical_rows(groups)) + [dict(prompt=p) for p in prompts]
        reader.check(BASE, test)
        reader.check(KEY, all_rows)
        for key, malformed in ((KEY, test), (BASE, all_rows), (BASE, fresh), (KEY, all_rows[:-1]),
                               (KEY, all_rows[:-1]+[dict(prompt="test", answer="no")])):
            self.assertRaises(ValueError, reader.run, key, malformed)

    def test_role_binding(self):
        _, stamp, _ = fixture()
        arm = dict(model=BASE, identity=stamp["base"], rows=responses(2, True, True, True))
        reader.validate(BASE, arm, 2, stamp)
        self.assertRaises(ValueError, reader.validate, KEY, dict(arm, model=KEY), 2, stamp)
        self.assertRaises(ValueError, reader.validate, BASE, dict(arm, rows=arm["rows"][::-1]), 2, stamp)
        k = reader.worker.PEERS[0]
        peer = dict(model=k, identity=dict(stamp["peers"][k], choice_prefix="bad"))
        with patch.object(reader.study, "validate"):
            self.assertRaises(ValueError, reader.validate, k, peer, 2, stamp)

    def test_correlated_story_intervals(self):
        # A gain in one phrasing and a loss on its counterpart cancel in every resampled story.
        for start in (0, 160):
            v = [0]*728
            v[start], v[start+80] = 1, -1
            self.assertEqual(study.retention_interval(v), [0., 0.])
            self.assertNotEqual(scores.paired_interval(v), [0., 0.])
        self.assertRaises(ValueError, study.retention_interval, v[:-1])
        self.assertEqual(study.retention_interval([1]*728), [100.,100.])

    def test_full_collection_and_archived_responses(self):
        rows = blind.rows()
        groups, stamp, prompts = fixture()
        history = study.historical_rows(groups)
        previous_rows = responses(808, True, True, False)
        for item, row in zip(previous_rows, history+groups["confirm32"], strict=True):
            item["answer"] = row["expected"]
            item["spaced"]["scores"] = [-1. if word == row["expected"] else -2. for word in row["choices"]]
        old = historical_report(groups, previous_rows)
        lost = deepcopy(previous_rows)
        for i in (0, 80, 81, 160, 728):
            lost[i]["answer"] = ""

        def invoke(key, packet):
            expected = reader.study.unlabeled(rows+history if key == KEY else rows)
            if key == KEY:
                expected.extend(dict(prompt=v) for v in prompts)
            self.assertEqual(packet, expected)
            output = responses(160, True, True, True)
            if key == KEY:
                for index,item in enumerate(lost,161):
                    item["index"] = index
                return dict(model=key, identity=dict(weights=stamp["weights"],parent=stamp["parent"]),
                            rows=output+lost)
            if key == BASE:
                return dict(model=key,identity=stamp["base"],rows=output)
            return dict(model=key,identity=stamp["peers"][key], rows=flatten(output,"spaced"))

        def process(cmd, *, input, **kwargs):
            return SimpleNamespace(stdout=json.dumps(invoke(cmd[-1],json.loads(input))))

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            inputs = rows, groups, prompts, stamp, old
            with (patch.multiple(study, FIRST=root/"first.json", REPORT=root/"result.json",
                                 CONTROLS=root/"controls.json"),
                  patch.multiple(reader, CONTROLS=root/"controls.json", RUN=root/"reading"),
                  patch.object(reader, "control_inputs", return_value=inputs),
                  patch.object(study, "candidate_stamp", return_value=stamp) as candidate,
                  patch.object(archive, "collect_arm", return_value=("hash", dict(rows=previous_rows))) as control,
                  patch.object(reader.subprocess, "run", side_effect=process) as nano,
                  patch.object(reader.study, "invoke", side_effect=invoke) as peers,
                  patch.object(reader.study, "validate")):
                self.assertRaises(FileNotFoundError, study.run)
                study.collect_controls()
                candidate.assert_not_called()
                self.assertEqual(nano.call_count, 1)
                self.assertRaises(FileExistsError, study.collect_controls)
                self.assertNotIn(KEY, json.loads(study.CONTROLS.read_text())["runs"])
                result = study.run(collect=True)
                control.assert_called_once_with(BASE,history,prompts,old["identity"],old)
                self.assertEqual(result["retained"]["changes"]["exact"]["losses"],4)
                self.assertEqual(result["retained"]["changes"]["ranked"]["losses"],0)
                self.assertEqual(result["previous_both"]["changes"]["exact"]["lost_indices"], [1,2])
                self.assertEqual(result["previous_both33"]["changes"]["exact"]["lost_indices"], [1])
                self.assertEqual(result["phrasing"]["changes"]["exact"]["losses"],1)
                self.assertEqual(set(result["fresh"]["results"]),set(study.MODELS))
                self.assertEqual(result["first"],study.digest(study.FIRST))
                self.assertEqual(study.run(),result)
                self.assertRaises(FileExistsError,study.run,True)
                old["history"]["primary33_original"]["results"][BASE]["exact"]["correct"] -= 1
                self.assertRaisesRegex(ValueError,"historical reading scores",study.run)
                (reader.RUN / (BASE+".json")).write_text("{}")
                self.assertRaisesRegex(ValueError,"digest",study.run)
                self.assertEqual(nano.call_count,2)
                self.assertEqual(peers.call_count,3)
