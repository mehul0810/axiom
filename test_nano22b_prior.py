"""Synthetic extra-retention checks. No weights or evaluation prompts required."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from evals import nano22b_prior as checks


class PriorChecks(unittest.TestCase):
    def setUp(self):
        baseline = checks.baseline()
        self.first = {m: {k: list(range(count)) for k,count in values.items()} for m,values in baseline.items()}

    def test_equal_scores_can_hide_losses(self):
        second = deepcopy(self.first)
        for mode in second:
            second[mode]["changed"][-1] = 28
        second["raw"]["instruction"][-1] = 127
        diff = checks.compare(self.first, second)
        self.assertEqual(diff["raw"]["instruction"], dict(before=6, after=6, gains=1, losses=1))
        self.assertEqual(diff["integrated"]["changed"], dict(before=21, after=21, gains=1, losses=1))
        self.assertNotIn("earlier", diff["raw"])

    def test_missing_groups_duplicates_and_drift(self):
        for value in ([0,0], [1,130], [True]):
            second = deepcopy(self.first)
            second["raw"]["program"] = value
            with self.assertRaisesRegex(ValueError, "invalid"):
                checks.compare(self.first, second)
        second = deepcopy(self.first)
        second["raw"]["tool"].pop()
        with self.assertRaisesRegex(ValueError, "reproduce"):
            checks.compare(second, self.first)
        del second["raw"]["tool"]
        with self.assertRaisesRegex(ValueError, "Missing"):
            checks.compare(self.first, second)

    def test_overlaps(self):
        checks.disjoint(["first", "second"], ["other"])
        for prompts in (["First", " first "], ["Other"]):
            with self.assertRaisesRegex(ValueError, "double-counted"):
                checks.disjoint(prompts, ["other"])

    def test_first_response_must_stop_and_have_fixed_cap(self):
        planner = Mock()
        planner.return_value.check.return_value.max_tokens = 160
        replies = [("ok", stopped, 1, "language") for stopped in (True,False,False,True)]
        with patch.object(checks.runtime,"generate_counted",side_effect=replies) as generate:
            result = checks.measure(None, planner, checks.nano.Tokenizer(), None, {}, [("a","b","ok")])
        self.assertEqual(result["raw"]["original"], [0])
        self.assertFalse(result["raw"]["changed"])
        self.assertEqual(result["integrated"]["changed"], [0])
        self.assertFalse(result["integrated"]["original"])
        self.assertEqual([c.args[-1] for c in generate.call_args_list], [160]*4)
        self.assertEqual([c.kwargs["raw"] for c in generate.call_args_list], [True, False]*2)

    def test_changed_summary_items_and_hashes_rejected(self):
        items = dict(before=self.first, after=deepcopy(self.first))
        record = dict(evidence={}, items=items, items_sha256=checks.public.digest(items), **checks.compare(**items))
        with patch.object(checks,"REPORT") as file, patch.object(checks,"identity",return_value={}):
            file.read_text.side_effect = lambda: json.dumps(record)
            self.assertEqual(checks.read(), record)
            record["integrated"]["changed"]["losses"] += 1
            with self.assertRaisesRegex(ValueError, "Inconsistent"):
                checks.read()
            items["after"]["raw"]["instruction"].pop()
            with self.assertRaisesRegex(ValueError, "evidence"):
                checks.read()
            record["items_sha256"] = checks.public.digest(items)
            record["evidence"] = {"prior":"changed"}
            with self.assertRaisesRegex(ValueError, "evidence"):
                checks.read()
