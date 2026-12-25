"""Keep extraction separate from final-answer tuning and ordinary assisted evaluation."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evals import workflows
from evals.workflow_cases import Case
from tuning import datasets, plans, train


class PlanTests(unittest.TestCase):
    def test_execution_and_rejection(self):
        for question, line, answer in (
            ("00:15 back 30 then forward 5", "clock 00:15 -30 +5", "23:50"),
            ("23:59 plus 2", "clock 23:59 +2", "00:01"),
            ("3 5 5 1", "join 3 5 5 1", "9"),
            ("3 5 6 7 1", "join 3 5 6 7 1", "11"),
            ("A 9 B 2 C 7 D 6", "low A9 B2 C7 D6", "BDCA"),
            ("A 9 B 2 C 7 D 6", "high A9 B2 C7 D6", "ACDB"),
            ("A B C D", "order CB BA DC", "DCBA"),
            ("A B C D", "order AB AC CD", ""),
            ("A B C D", "order AB BA CD", ""),
            ("A B C D", "order AB BC CE", ""),
            ("A 9 B 2 C 7 D 6", "high A9 B2 C7 X6", ""),
            ("A 9 B 2 C 7 D 7", "high A9 B2 C7 D7", ""),
            ("12:00 30", "clock 12:00 +20", ""),
            ("25:00 30", "clock 25:00 +30", ""),
            ("3 5 6 7", "join 3 5 6 7\nprint()", ""),
            ("3 5 6 7", "join 3 5 6 7" + " " * 128, ""),
        ):
            with self.subTest(line=line):
                self.assertEqual(plans.solve(question, line), answer)

    def test_dataset_protocol_and_profile(self):
        splits, manifest = datasets.build(plans.PROFILE)
        self.assertEqual(manifest["system_sha256"], datasets.digest(plans.SYSTEM.encode()))
        self.assertEqual(manifest["splits"]["holdout"]["sha256"],
                         "6585014f51d32c8a3d3caafdf7cede0022c9457b348a051d316e7a6fc2bc4157")
        self.assertEqual(len(splits["train"]), 2048)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            datasets.build("typo")

    def test_direct_control_uses_same_questions_and_grader(self):
        held = datasets.cases(datasets.build(plans.PROFILE)[0]["holdout"])
        with patch.object(workflows, "run", return_value={"summary": {"pass": 200}}) as run:
            self.assertEqual(workflows.main(["--transfer296", "--assist", "--domain-bases"]), 0)
        cases, args = run.call_args.args
        self.assertEqual(cases, held)
        self.assertTrue(args.domain_bases and args.assist)
        self.assertIsNone(getattr(args, "profile", None))
        self.assertIsNone(args.adapters)
        self.assertEqual((args.thinking, args.max_tokens), ("off", 384))

    def test_generation_matches_training_prefix_and_never_sees_answer(self):
        question = "From 23:50 add 15 minutes."
        case = Case("hidden_family_000", "reasoning", question, "secret")
        line = "clock 23:50 +15"
        tokenizer = Mock(all_special_ids=[], eos_token_id=2)
        tokenizer.encode.return_value = [4]
        event = SimpleNamespace(text=line, finish_reason="stop", generation_tokens=9)
        with patch.object(train, "encode_chat", return_value=[1]) as training, patch.object(
                workflows, "encode_chat", return_value=[1]) as generation, patch.object(
                workflows, "make_repetition_processors", return_value=[]):
            train.encode_pair(tokenizer, question, line, system=plans.SYSTEM)
            for finish, answer in (("stop", "00:05"), ("length", "")):
                event.finish_reason = finish
                row = {}
                result = workflows.infer(case, row, None, tokenizer, Mock(return_value=[event]),
                                         Mock(), 384, 4096, 128, assisted=True, profile=plans.PROFILE)
                self.assertEqual(result, answer)
                self.assertEqual(row["plan"], line)
                self.assertEqual(generation.call_args.args, training.call_args.args)
                self.assertEqual(generation.call_args.args[1], [
                    {"role": "system", "content": plans.SYSTEM},
                    {"role": "user", "content": question}])
