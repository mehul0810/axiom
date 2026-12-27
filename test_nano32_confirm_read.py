"""CPU-only confirmation fixtures. No private response files or checkpoints required."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evals import nano32_confirm_read as confirm
from evals.nano32_confirm_read import BASE, KEY, reading
from test_nano32_reading import packet, responses


def fixture():
    fresh = packet(80)
    for i, row in enumerate(fresh):
        row["skill"] = confirm.study.data.SKILLS[i // 20]
        row["change"] = "facts" if i % 20 < 10 else "question"
        row["passage"] = f"scene{i if row['change'] == 'facts' else i // 2 * 2}"
        row["control"] = f"control{i if row['change'] == 'question' else i // 2 * 2}"
    groups = {}
    for name, size, _ in confirm.HISTORY:
        groups[name] = [dict(row, prompt=name + row["prompt"]) for row in packet(size)]
    stamp = dict(candidate=KEY, score_key=reading.KEY, parent="base", weights="new",
                 base=dict(parent="old", weights="base"))
    return fresh, groups, stamp


class Confirmation(unittest.TestCase):
    def test_packet_is_complete_and_pairs_stay_together(self):
        fresh, groups, _ = fixture()
        confirm.check_packet(fresh, groups)
        for change in (dict(prompt=groups["fresh"][0]["prompt"]), dict(skill="other"),
                       dict(expected=fresh[1]["expected"]), dict(control="other")):
            bad = [dict(fresh[0], **change), *fresh[1:]]
            self.assertRaises(ValueError, confirm.check_packet, bad, groups)
        groups["retention"].pop()
        self.assertRaises(ValueError, confirm.check_packet, fresh, groups)

    def test_previous_candidate_cannot_fill_confirmation_slot(self):
        fresh, _, stamp = fixture()
        prompts = confirm.study.unlabeled(fresh)
        self.assertRaises(ValueError, confirm.reader.run, reading.KEY, prompts)
        self.assertRaises(ValueError, confirm.reader.run, KEY, fresh)
        prompts[0]["choices"] = ["x"] * 4
        self.assertRaises(ValueError, confirm.reader.run, KEY, prompts)
        arm = dict(model=KEY, identity=dict(parent="base", weights="new"),
                   rows=responses(2, True, True, True))
        original = deepcopy(arm)
        confirm.validate(KEY, arm, 2, stamp)
        self.assertEqual(arm, original)
        for stale in (dict(arm, model=reading.KEY), dict(arm, identity=stamp["base"]),
                      dict(arm, rows=arm["rows"][::-1])):
            self.assertRaises(ValueError, confirm.validate, KEY, stale, 2, stamp)
        self.assertRaises(ValueError, confirm.validate, reading.KEY, dict(arm, model=reading.KEY), 2, stamp)

    def test_first_collection_and_recount_with_every_historical_boundary(self):
        fresh, groups, stamp = fixture()
        history = confirm.historical_rows(groups)
        prior = dict(identity=stamp["base"])
        archive = dict(rows=responses(328, True, True, False))
        for name, n, diagnostic in confirm.HISTORY:
            for field, boundary in ((name, "spaced" if diagnostic else "original"), (diagnostic, "original")):
                if field:
                    outputs = reading.prior.prior.flatten(archive["rows"][:n], boundary)
                    prior[field] = dict(results={BASE: confirm.scores.report(groups[name], outputs)})

        def invoke(key, prompts):
            expected = fresh + history if key == KEY else fresh
            self.assertEqual(prompts, confirm.study.unlabeled(expected))
            if key == KEY:
                return dict(model=key, identity=dict(parent="base", weights="new"),
                            rows=responses(408, False, False, True))
            rows = responses(80, True, True, False)
            if key == BASE:
                return dict(model=key, identity=stamp["base"], rows=rows)
            return dict(model=key, identity={}, rows=reading.prior.prior.flatten(rows, "spaced"))

        def process(cmd, *, input, **kwargs):
            return SimpleNamespace(stdout=json.dumps(invoke(cmd[-1], json.loads(input))))

        validate = confirm.prior.validate

        def check(key, arm, n, pin):
            if key in confirm.worker.PEERS:
                self.assertEqual(len(arm["rows"]), 80)
            else:
                validate(key, arm, n, pin)

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            with (patch.multiple(confirm, FIRST=root / "first.json", REPORT=root / "report.json",
                                 RUN=root / "confirm_read"),
                  patch.object(confirm, "inputs", return_value=(fresh, groups, stamp, prior)),
                  patch.object(confirm.prior, "collect_arm", return_value=("sha", archive)) as archived,
                  patch.object(confirm.prior, "validate", side_effect=check),
                  patch.object(confirm.subprocess, "run", side_effect=process) as nano,
                  patch.object(confirm.study, "invoke", side_effect=invoke) as peers):
                self.assertRaises(FileNotFoundError, confirm.run)
                result = confirm.run(collect=True)
                archived.assert_called_once_with(BASE, history, prior["identity"], prior)
                self.assertEqual(set(result["runs"]), set(confirm.MODELS))
                self.assertEqual(set(result["models"]), set(confirm.MODELS))
                self.assertEqual(set(result["fresh"]["results"]), set(reading.MODELS))
                self.assertEqual(result["identity"]["candidate"], KEY)
                self.assertEqual(result["first"], confirm.digest(confirm.FIRST))
                self.assertEqual(result["retained"]["changes"]["exact"]["losses"], 328)
                self.assertEqual(result["retained"]["changes"]["ranked"]["losses"], 208)
                self.assertEqual(result["retained"]["changes"]["ranked"]["gains"], 120)
                self.assertEqual(result["history"]["structured_original"]["changes"]["ranked"]["gains"], 48)
                self.assertEqual(result["fresh"]["changes"]["exact"]["pairs"]["losses"], 40)
                self.assertEqual(confirm.run(), result)
                self.assertRaises(FileExistsError, confirm.run, True)
                (confirm.RUN / (KEY + ".json")).write_text("{}")
                self.assertRaisesRegex(ValueError, "digest", confirm.run)
                self.assertEqual(nano.call_count, 2)
                self.assertEqual(peers.call_count, 3)


if __name__ == "__main__":
    unittest.main()
