"""Synthetic CPU checks for changed decoder paths and exact earlier success sets."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from evals import nano22b_retention as report


class RetentionTests(unittest.TestCase):
    def test_raw_counts_prevent_masked_regressions(self):
        correct = {k: {s:set(range(n)) for s,n in report.pilot.BASELINE.items()}
                   for k in (report.parent.BASE, *report.data.ARMS)}
        correct["balanced"]["earlier"].remove(0)
        correct["balanced"]["earlier"].add(310)
        diff = report.compare(correct)
        self.assertEqual(diff["balanced"]["earlier"], dict(before=271, after=271, gains=1, losses=1))
        correct[report.parent.BASE]["familiar"].remove(1)
        with self.assertRaisesRegex(ValueError, "raw 2.1"):
            report.compare(correct)

    def test_replay_checks_routes_and_only_regenerates_headers(self):
        tok = report.nano.Tokenizer()
        requests = [dict(id=i, prompt=f"item {i}") for i in range(3)]
        archive = [dict(id=i, route=k, prompt_tokens=len(report.nano.prompt_ids(tok,r["prompt"],384)))
                   for i,(k,r) in enumerate(zip(("instruction","fallback","header"), requests, strict=True))]
        archive[0]["answer"] = "prior"
        net, planner = Mock(), Mock()
        net.decide.side_effect = [("instruction","prior"), ("fallback",None), ("program","new")]
        planner.return_value.check.return_value.max_tokens = 384
        with patch.object(report.runtime, "generate_counted", return_value=("new",True,2,"program")) as gen:
            answers = report.replay(None, net, tok, requests, archive, planner)
            self.assertEqual(set(answers), {2})
            self.assertEqual(answers[2]["answer"], "new")
            gen.assert_called_once_with(None, net, tok, report.nano.prompt_ids(tok,"item 2",384), 384)
            net.decide.side_effect = [("instruction","different")]
            with self.assertRaisesRegex(ValueError, "inherited"):
                report.replay(None, net, tok, requests, archive, planner)
            requests[0]["expected"] = "gold"
            with self.assertRaisesRegex(ValueError, "extra fields"):
                report.replay(None, net, tok, requests, archive, planner)

    @patch.object(report, "SIZES", dict(reading=1, history_excluding_expanded=2, familiar=2))
    def test_header_changes_cover_historical_and_familiar_grading(self):
        cases = [dict(prompt=str(i),grade="exact",expected="yes") for i in range(5)]
        turns = [("x","3","yes"), ("x","4","yes")]
        ok = dict(answer="yes", finish_reason="stop", route="header")
        bad = dict(answer="no", finish_reason="stop", route="header")
        archive = [{report.parent.KEY:r} for r in (ok,bad,ok,ok)] + [{}]
        answers = {0:bad, 1:ok, 2:ok, 3:dict(ok,finish_reason="length")}
        scores = report.integrated(cases,archive,answers,turns)
        self.assertEqual(scores["reading"]["losses"],1)
        self.assertEqual(scores["history_excluding_expanded"]["gains"],1)
        self.assertEqual(scores["familiar"],dict(total=2,rerun=1,gains=0,losses=1))
        answers.pop(3)
        with self.assertRaisesRegex(ValueError, "header"):
            report.integrated(cases,archive,answers,turns)

    def test_write_once_before_load(self):
        with patch.object(report,"REPORT",Path(__file__)), patch.object(report.train,"audit") as audit:
            with self.assertRaises(FileExistsError):
                report.main()
            audit.assert_not_called()
