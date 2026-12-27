"""Synthetic replay, identity and retention checks. No model or private response access."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evals import nano38_reading as r
from evals.nano38_reading import BASE, KEY, MODELS, PAIR, RAW, controls
from model.nano31 import runtime as trunk
import test_nano36_reading as fixtures


def answers(extra):
    return [dict(answer=word, stopped=True, generation_tokens=2) for _, word in extra]


class Reading38(unittest.TestCase):
    def test_each_older_panel_retains_its_own_label(self):
        self.assertEqual([prior for _, prior in r.CROSSOVERS],
                         ["both", "previous_both", "previous_both35", "previous_both34", "previous_both33"])
        self.assertEqual(len(r.CROSSOVERS), len({prior for _,prior in r.CROSSOVERS}))

    def test_controls_are_unlabeled_and_models_cannot_be_interchanged(self):
        packet = controls.public_rows()
        self.assertEqual(len(packet), 240)
        for key in (*MODELS, *RAW):
            controls.worker.check(key, packet, 32)
        for row in (dict(packet[0], expected="secret"), dict(packet[0], choices=[1, 2, 3, 4])):
            self.assertRaises(ValueError, controls.worker.check, KEY, [row], 32)
        self.assertRaises(ValueError, controls.worker.check, r.old.BASE, packet, 32)
        self.assertRaises(ValueError, controls.worker.check, KEY, packet, 96)
        self.assertRaises(ValueError, r.slots, dict.fromkeys(RAW))
        self.assertRaises(ValueError, r.comparison, [], [], dict.fromkeys(PAIR), RAW)
        first = dict(model=RAW[1], identity={}, rows=[dict(answer="", index=1, stopped=False, generation_tokens=31)])
        self.assertRaises(ValueError, controls.validate, first, KEY, {}, [packet[-1]], 32)
        self.assertRaises(ValueError, controls.validate, first, RAW[1], {}, [packet[-1]], 32)
        first["rows"][0]["generation_tokens"] = 32
        controls.validate(first, RAW[1], {}, [packet[-1]], 32)

    def test_every_historical_pair_stays_together(self):
        self.assertEqual(r.PREVIOUS, 1208)
        self.assertEqual(len(r.CROSSOVERS), 5)
        deltas = [0] * r.PREVIOUS
        for i in range(0, 800, 160):
            deltas[i] = 1
            deltas[i+80] = -1
        self.assertEqual(r.interval(deltas), [0., 0.])
        self.assertRaises(ValueError, r.interval, deltas[:-160])

    def test_missing_3_7_response_digest_cannot_trigger_inference(self):
        with (patch.object(controls, "previous", return_value=dict(runs=dict(reading="0"*64, history=None))),
              patch.object(controls.subprocess, "run") as worker):
            self.assertRaisesRegex(ValueError, "answer seals", r.archive)
            worker.assert_not_called()

    def test_archive_preserves_36_and_37_prompts_without_swapping_answers(self):
        current = dict(candidate=BASE)
        first = dict(current, runs=dict(reading="a"*64, history="b"*64))
        history = {k: [k] * n for k, n, _ in r.old.HISTORY}
        previous = [q for group in history.values() for q in group]
        prior = (history, previous, [None]*80, [], {}, ["3.6"]*80, [])
        answers37 = list(range(320+len(previous)+80))
        with (patch.object(controls, "previous", return_value=first),
              patch.object(r.old, "identity", return_value=current),
              patch.object(r.old, "archive", return_value=prior),
              patch.object(r.old, "collect_candidate", return_value=(first, answers37)) as collect):
            groups, joined, prompts, past, _, missing = r.archive()
            collect.assert_called_once_with(current, previous, prompts, first)
            self.assertEqual(joined, groups["primary37"]+groups["crossover37"]+previous)
            self.assertEqual(past, answers37[:160]+answers37[320:])
            self.assertEqual(missing[0], (r.old.controls.questions()[1], answers37[160:240]))
            self.assertEqual(missing[1], (["3.6"]*80, answers37[240:320]))

    def test_lost_missing_pair_counts_even_if_total_matches(self):
        extra = controls.questions()[1]
        before, after = answers(extra), answers(extra)
        before[1]["answer"], after[3]["answer"] = "wrong", "wrong"
        block = r.abstention(extra, {BASE: before, KEY: after}, PAIR)
        counts = r.missing_scores(block, PAIR)
        self.assertEqual(counts[BASE], counts[KEY])
        self.assertEqual(block["changes"]["both"]["lost_indices"], [2])
        block["results"][KEY]["both"] += 1
        self.assertRaises(ValueError, r.missing_scores, block, PAIR)

    def test_independent_base_outputs_and_full_history_recount(self):
        fresh, extra = controls.questions()
        with patch.multiple(fixtures, r=r, BASE=BASE):
            groups, history, prompts, past, prior = fixtures.historical_inputs()
        missing = []
        for panel, label in ((r.old.controls, "abstention"), (r.old.old.controls, "previous_abstention")):
            cohort = panel.questions()[1]
            missing.append((cohort, answers(cohort)))
            prior[label] = dict(results={BASE: dict(total=40, answerable=40, unknown=40, both=40)})
        frozen = controls.worker.identity(RAW[0], json.loads(trunk.PIN.read_text()))
        prior["models"] = {BASE: dict(parent=frozen["weights"])}
        model = dict(base=frozen["weights"], weights="new", parent="old")
        current = dict(models={k: dict(weights=k, parent=model["base"]) for k in MODELS},
                       controls={k: "a"*64 for k in (BASE, *r.PEERS, RAW[0])},
                       unassisted_models={RAW[0]: frozen, RAW[1]: controls.worker.identity(RAW[1], model)})
        control_pin = dict(identity=dict(unassisted={RAW[0]: frozen}), runs=current["controls"])
        rows = fixtures.answers(fresh) + answers(extra)
        peers = {k: deepcopy(rows) for k in current["controls"]}
        for key in r.PEERS:
            for row in peers[key][:160]:
                row.pop("original")

        changed = deepcopy(past)
        for i in (0, 80, 160, 320, 480, 640, r.PREVIOUS):
            changed[i]["answer"] = ""
        changed[1]["original"]["scores"] = [-4.] * 4
        changed[240]["spaced"]["scores"] = [-4.] * 4
        full = rows + deepcopy(missing[0][1] + missing[1][1]) + changed
        full[240]["answer"] = "unknown"
        full[399]["answer"] = "wrong"
        raw = deepcopy(rows)
        raw[0]["answer"] = raw[161]["answer"] = "wrong"
        outputs = {560: full[:560], 1048: full[560:-80], 80: full[-80:], 240: raw}

        def generate(cmd, *, input, **kwargs):
            packet = json.loads(input)
            key = RAW[1] if len(packet) == 240 else KEY
            controls.worker.check(key, packet, 32)
            self.assertEqual(cmd[-2:], [key, "32"])
            if len(packet) == 560:
                self.assertEqual(packet[:240], controls.public_rows())
                self.assertEqual(packet[240:400], [dict(prompt=q) for xs, _ in missing for q, _ in xs])
            if key == RAW[1]:
                self.assertEqual(packet, controls.public_rows())
            arm = [dict(v, index=i) for i, v in enumerate(outputs[len(packet)], 1)]
            info = current["models" if key == KEY else "unassisted_models"][key]
            return SimpleNamespace(stdout=json.dumps(dict(model=key, identity=info, rows=arm)))

        archive = (groups, history, prompts, past, prior, missing)
        with (TemporaryDirectory() as name, redirect_stdout(StringIO()),
              patch.multiple(r, FIRST=Path(name)/"first", REPORT=Path(name)/"report"),
              patch.object(r, "identity", return_value=current),
              patch.object(r, "archive", return_value=archive),
              patch.object(controls, "controls", side_effect=lambda: deepcopy(peers)),
              patch.object(controls, "RUN", Path(name)/"worker"),
              patch.object(controls.subprocess, "run", side_effect=generate) as worker):
            self.assertRaises(FileNotFoundError, r.run)
            result = r.run(True)
            self.assertEqual(result["fresh"]["results"][KEY]["exact"]["correct"], 80)
            self.assertEqual(result["previous_abstention"]["changes"]["both"]["lost_indices"], [1])
            self.assertEqual(result["older_abstention"]["changes"]["both"]["lost_indices"], [40])
            self.assertEqual(result["lost"]["primary37_original_ranked"], 1)
            self.assertEqual(result["lost"]["primary37_ranked"], 0)
            self.assertEqual(result["retained"]["changes"]["exact"]["losses"], 6)
            self.assertEqual(result["retained"]["changes"]["ranked"]["losses"], 1)
            self.assertEqual(result["lost"]["phrasing"], 1)
            for field, _ in r.CROSSOVERS:
                self.assertEqual(result["lost"][field+"_exact"], 1)
            with patch.object(r.public_worker, "verified", return_value=json.dumps(prior)):
                matrix, lost = r.validate_extra(result, model, control_pin)
                self.assertEqual(matrix[RAW[0]]["reading"], 80)
                self.assertEqual(matrix[RAW[1]]["reading"], 79)
                self.assertEqual(matrix[RAW[1]]["complete"], 39)
                self.assertEqual(lost["older_abstention_both"], 1)
                self.assertRaises(ValueError, r.validate_extra, result, dict(model, base="wrong"), control_pin)
                altered = deepcopy(result)
                altered["unassisted"]["both"]["results"][RAW[1]]["exact"]["correct"] += 1
                self.assertRaises(ValueError, r.validate_extra, altered, model, control_pin)
            self.assertEqual(result, r.run())
            self.assertRaises(FileExistsError, r.run, True)
            first = json.loads(r.FIRST.read_text())
            first["runs"]["unassisted"] = None
            self.assertRaises(ValueError, r.collect_candidate, current, history, prompts, missing, first)
            (controls.RUN/("fresh-"+RAW[1]+".json")).write_text("{}")
            self.assertRaisesRegex(ValueError, "digest", r.run)
            self.assertEqual(worker.call_count, 4)


if __name__ == "__main__":
    unittest.main()
