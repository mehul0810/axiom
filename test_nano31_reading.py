"""Synthetic reading comparisons, independent of local weights and evaluation data."""
from copy import deepcopy
import unittest

from evals import nano31_reading as reading
from evals.nano31_reading import BASE, KEY


def packet():
    words = ["aa", "bb", "cc", "dd"]
    return [dict(choices=words, expected=words[i], position=i, skill="synthetic", change="facts",
                 prompt=f"q{i}", control="control") for i in range(2)]


def responses(exact, spaced, original):
    def score(correct, index):
        values = [-2.] * 4
        values[index if correct else 3] = -1.
        return dict(scores=values, rank=[1] * 4, lengths=[1] * 4, control=[-3.] * 4)
    return [dict(index=i + 1, answer=r["expected"] if exact else "", stopped=True, generation_tokens=2,
                 spaced=score(spaced, i), original=score(original, i)) for i, r in enumerate(packet())]


class Reading(unittest.TestCase):
    def test_worker_refuses_labels_and_duplicate_alternatives(self):
        self.assertRaises(ValueError, reading.reader.run, KEY, packet())
        unlabeled = reading.study.unlabeled(packet())
        self.assertEqual(set(unlabeled[0]), {"prompt", "control", "choices"})
        self.assertRaises(ValueError, reading.reader.run, "unknown", unlabeled)
        unlabeled[0]["choices"] = ["same"] * 4
        self.assertRaises(ValueError, reading.reader.run, KEY, unlabeled)

    def test_invalid_run_identity_and_incomplete_generation(self):
        stamp = dict(parent="old", weights="new")
        arm = dict(identity=stamp, model=KEY, rows=responses(True, False, True))
        reading.validate(KEY, arm, 2, stamp)
        for invalid in (dict(arm, identity=dict(stamp, weights="other")),
                        dict(arm, rows=arm["rows"][::-1]), dict(arm, model=BASE)):
            self.assertRaises(ValueError, reading.validate, KEY, invalid, 2, stamp)
        for change in (dict(stopped=False), dict(generation_tokens=33), dict(index=True), dict(answer=7)):
            bad = deepcopy(arm)
            bad["rows"][0].update(change)
            self.assertRaises(ValueError, reading.validate, KEY, bad, 2, stamp)

    def test_new_questions_and_archive_offsets_use_the_original_scoring_boundary(self):
        groups = {name: packet() for name in ("fresh", "structured", "previous", "retention")}
        a, b = responses(True, False, True), responses(False, True, False)
        arms = {BASE: b + a, KEY: a + b + b + a}
        for key in reading.worker.PEERS:
            arms[key] = reading.prior.flatten(a + b, "spaced")
        archive = dict(rows=a + b)
        old = {}
        for group, block, boundary in (("fresh", a, "spaced"), ("original_boundary", a, "original"),
                                       ("retention", b, "original")):
            original = reading.scores.report(packet(), reading.prior.flatten(block, boundary))
            old[group] = dict(results={BASE: original})
        result = reading.reconcile(groups, arms, old, archive)
        self.assertEqual(set(result["fresh"]["results"]), set(reading.MODELS))
        self.assertEqual(result["fresh"]["changes"]["exact"]["gains"], 2)
        self.assertEqual(result["structured"]["changes"]["exact"]["losses"], 2)
        self.assertEqual(result["previous"]["changes"]["ranked"]["gains"], 2)
        self.assertEqual(result["previous_original"]["changes"]["ranked"]["losses"], 2)
        self.assertEqual(result["retention"]["changes"]["ranked"]["gains"], 2)
        self.assertRaises(ValueError, reading.reconcile, groups, arms, old, dict(rows=b + a))
