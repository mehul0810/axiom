"""Synthetic comparisons and seal checks. Never open a local response or load a model."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evals import nano32_reading as reading
from evals.nano32_reading import BASE, KEY


def packet(n):
    words = ["aa", "bb", "cc", "dd"]
    return [dict(choices=words, expected=words[i % 4], position=i % 4, skill="synthetic",
                 change="facts", prompt=f"q{i}", control="control", style=("a", "b")[i % 4 // 2])
            for i in range(n)]


def responses(n, exact, spaced, original):
    def score(correct, position):
        values = [-2.] * 4
        values[position if correct else (position + 1) % 4] = -1.
        return dict(scores=values, rank=[1] * 4, lengths=[1] * 4, control=[-3.] * 4)
    return [dict(index=i + 1, answer=r["expected"] if exact else "", stopped=True, generation_tokens=2,
                 spaced=score(spaced, i % 4), original=score(original, i % 4))
            for i, r in enumerate(packet(n))]


class Reading(unittest.TestCase):
    def test_worker_and_identity_checks(self):
        self.assertRaises(ValueError, reading.reader.run, KEY, packet(2))
        unlabeled = reading.study.unlabeled(packet(2))
        self.assertEqual(set(unlabeled[0]), {"prompt", "control", "choices"})
        self.assertRaises(ValueError, reading.reader.run, "unknown", unlabeled)
        unlabeled[0]["choices"] = ["same"] * 4
        self.assertRaises(ValueError, reading.reader.run, KEY, unlabeled)
        stamp = dict(parent="old", weights="new", base=dict(parent="p", weights="old"))
        for key in (KEY, BASE):
            identity = stamp["base"] if key == BASE else dict(parent="old", weights="new")
            arm = dict(identity=identity, model=key, rows=responses(2, True, False, True))
            reading.validate(key, arm, 2, stamp)
            for invalid in (dict(arm, identity=dict(identity, weights="other")),
                            dict(arm, rows=arm["rows"][::-1]), dict(arm, model="other")):
                self.assertRaises(ValueError, reading.validate, key, invalid, 2, stamp)
            for change in (dict(stopped=False), dict(generation_tokens=33), dict(index=True), dict(answer=7)):
                bad = deepcopy(arm)
                bad["rows"][0].update(change)
                self.assertRaises(ValueError, reading.validate, key, bad, 2, stamp)

    def test_complete_pairs_and_style_breakdown(self):
        rows = packet(4)
        a = responses(4, True, True, False)
        b = responses(4, False, False, True)
        arms = {BASE: reading.prior.prior.flatten(b[:2] + a[2:], "spaced"),
                KEY: reading.prior.prior.flatten(a[:2] + b[2:], "spaced")}
        result = reading.evaluate(rows, arms, styles=True)
        self.assertEqual(result["results"][KEY]["style"]["a"]["exact"]["both"], 1)
        changes = result["changes"]
        reference = reading.scores.compare(rows, arms[BASE], arms[KEY])
        for method in ("exact", "ranked"):
            for key, value in reference[method].items():
                self.assertEqual(changes[method][key], value)
            self.assertEqual(changes["style"]["a"][method]["pairs"]["gains"], 1)
            self.assertEqual(changes["style"]["b"][method]["pairs"]["losses"], 1)
            self.assertEqual(changes[method]["pairs"]["ci95_pp"], [-100., 100.])
            self.assertEqual(changes["skill"]["synthetic"][method], changes[method])
            self.assertEqual(changes["change"]["facts"][method], changes[method])
        rows[0]["style"] = "b"
        self.assertRaises(ValueError, reading.evaluate, rows, arms, True)

    def test_all_historical_questions_and_diagnostics(self):
        fresh = packet(80)
        groups = dict(fresh=packet(80), structured=packet(48), previous=packet(80), retention=packet(120))
        a, b = responses(80, True, False, True), responses(80, False, True, False)
        arms = {BASE: b, KEY: list(a)}
        for key in reading.worker.PEERS:
            arms[key] = reading.prior.prior.flatten(a, "spaced")
        old, archived = {}, dict(rows=[])
        for group, diagnostic, win in (("fresh", "original_boundary", True),
                                       ("structured", "structured_original", False),
                                       ("previous", "previous_original", True),
                                       ("retention", None, False)):
            n = len(groups[group])
            arms[KEY].extend(responses(n, win, win, not win))
            block = responses(n, not win, not win, win)
            archived["rows"].extend(block)
            for field, boundary in ((group, "spaced" if diagnostic else "original"), (diagnostic, "original")):
                if field:
                    outputs = reading.prior.prior.flatten(block, boundary)
                    old[field] = dict(results={BASE: reading.scores.report(groups[group], outputs)})
        result = reading.reconcile(fresh, groups, arms, old, archived)
        self.assertEqual(set(result["fresh"]["results"]), set(reading.MODELS))
        self.assertEqual(result["fresh"]["changes"]["exact"]["gains"], 80)
        self.assertEqual(result["fresh"]["changes"]["ranked"]["losses"], 80)
        self.assertEqual(result["original_boundary"]["changes"]["ranked"]["gains"], 80)
        self.assertEqual(set(result["history"]), set(old))
        self.assertEqual(result["history"]["structured_original"]["changes"]["ranked"]["gains"], 48)
        self.assertEqual(result["history"]["previous_original"]["changes"]["ranked"]["losses"], 80)
        self.assertEqual(result["retained"]["results"][KEY]["total"], 328)
        self.assertEqual(result["retained"]["changes"]["ranked"]["gains"], 280)
        self.assertEqual(result["retained"]["changes"]["exact"]["losses"], 168)
        self.assertEqual(result["retained"]["changes"]["exact"]["pairs"]["losses"], 84)
        old["original_boundary"]["results"][BASE]["ranked"]["correct"] = -1
        self.assertRaises(ValueError, reading.reconcile, fresh, groups, arms, old, archived)

    def test_offline_recount_never_invokes_a_worker_or_replaces_a_seal(self):
        stamp = dict(parent="old", weights="new")
        archive = dict(identity={}, runs={})
        fake = (packet(4), {k: packet(2) for k, _, _ in reading.HISTORY}, stamp, archive)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            with (patch.multiple(reading, FIRST=root / "first.json", REPORT=root / "report.json",
                                 RUN=root / "arms", MODELS=(KEY,)),
                  patch.object(reading, "inputs", return_value=fake),
                  patch.object(reading.prior, "collect_arm", return_value=("hash", {})) as replay,
                  patch.object(reading, "reconcile", return_value=dict(
                      fresh=dict(results={}, changes=dict(exact={}, ranked={})),
                      original_boundary=dict(results={}, changes=dict(exact={}, ranked={})),
                      history={}, retained=dict(results={}, changes=dict(exact={}, ranked={})))),
                  patch.object(reading.subprocess, "run", side_effect=AssertionError("worker invoked"))):
                self.assertRaises(FileNotFoundError, reading.run)
                reading.RUN.mkdir()
                rows = fake[0] + reading.historical_rows(fake[1])
                path = reading.RUN / (KEY + ".json")
                identity = dict(inputs=reading.public.digest(reading.study.unlabeled(rows)), model=KEY, stamp=stamp)
                arm = dict(identity=stamp, model=KEY, rows=responses(len(rows), True, False, True))
                reading.save(path, dict(identity=identity, arm=arm))
                saved = reading.run(collect=True)
                replay.assert_called_once_with(BASE, rows[4:], {}, archive)
                self.assertEqual(reading.run(), saved)
                self.assertRaises(FileExistsError, reading.run, True)
                path.write_text(json.dumps({"different": True}))
                self.assertRaises(ValueError, reading.run)
                self.assertEqual(json.loads(reading.REPORT.read_text()), saved)


if __name__ == "__main__":
    unittest.main()
