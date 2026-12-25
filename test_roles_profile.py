"""Acceptance and isolation checks for the 2.9.7 experiment."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evals import workflows
from tuning import datasets, plans, roles


class RoleTests(unittest.TestCase):
    def test_inputs_come_from_visible_question(self):
        for prompt, operator, expected in (
            ("23:58 delay 5 then advance 2", "clock add subtract", "00:01"),
            ("00:03 back 4", "clock subtract", "23:59"),
            ("Prepare 9, parallel 2, 6, 5, wrap 1", "parallel", "16"),
            ("Setup 3, jobs 7 and 7, finish 3", "parallel", "13"),
            ("B=3 A=5 Z=7 Y=6", "highest", "ZYAB"),
            ("B=3 A=5 Z=7 Y=6", "lowest", "BAYZ"),
            ("F follows K. B precedes K. F beats H.", "order after before before", "BKFH"),
            ("B after A. D after C. C after B.", "order after after after", "ABCD"),
            ("B precedes C. D after C. A precedes B.", "order before after before", "ABCD"),
        ):
            with self.subTest(prompt=prompt, operator=operator):
                self.assertEqual(roles.solve(prompt, operator), expected)

    def test_decline_incomplete_ambiguous_or_out_of_bounds(self):
        for prompt, operator in (
            ("A B B C C D", "order before before"),
            ("A B B C C D", "order before before before before"),
            ("A B B C C D", "order AB BC CD"),
            ("A B B A C D", "order before before before"),
            ("A B A C C D", "order before before before"),
            ("A B B C C D", "order before after before"),
            ("A B B C C D", "order before before before\nparallel"),
            ("A=2 B=2 C=4 D=7", "highest"),
            ("A B C D 5 7 8 9", "lowest"),
            ("A=2 B=3 C=4 D=7", "parallel"),
            ("14:10 8 7", "clock add"),
            ("14:10 8 7", "parallel"),
            ("24:10 1", "clock add"),
            ("14:10 0", "clock subtract"),
            ("2 4 5 8", "parallel" + " " * 128),
            ("x" * 2048 + "2 3 4 5", "parallel"),
            ("2 3 4 5", "join 2 3 4 5"),
            ("2 3 4 5", None),
        ):
            with self.subTest(prompt=prompt[:40], operator=operator):
                self.assertEqual(roles.solve(prompt, operator), "")

    def test_frozen_packet_and_canonical_names(self):
        _, summary = datasets.build(roles.PROFILE)
        self.assertEqual(summary["splits"]["holdout"]["sha256"],
                         "3841bd4243fac394fd36b97ec39865650a58bc9ff0c95d92df0801f4f36e3e31")
        self.assertEqual(summary["system_sha256"], datasets.digest(roles.SYSTEM.encode()))
        for first, second in ((roles.PROFILE, plans.PROFILE), (plans.PROFILE, roles.PROFILE)):
            with self.assertRaisesRegex(ValueError, "matching profile"):
                datasets.prepare(first, second)

    def test_cross_packet_control_keeps_protocol_and_full_packet(self):
        for flag, profile, dataset in (("--transfer296", roles.PROFILE, plans.PROFILE),
                                       ("--transfer297", plans.PROFILE, roles.PROFILE)):
            expected = datasets.cases(datasets.build(dataset)[0]["holdout"])
            with patch.object(workflows, "run", return_value={"summary": {"pass": 200}}) as run:
                self.assertEqual(workflows.main([flag, "--assist", "--adapters", "trial", "--profile", profile]), 0)
            cases, args = run.call_args.args
            self.assertEqual(cases, expected)
            self.assertEqual((args.profile, args.adapters), (profile, "trial"))

    def test_keep_single_arm_reports_out_of_training_storage(self):
        with TemporaryDirectory() as tmp, patch.object(datasets, "ROOT", Path(tmp).resolve()):
            target = datasets.ROOT / "runs" / "trial" / "comparison.json"
            target.parent.mkdir(parents=True)
            with redirect_stderr(StringIO()), patch.object(workflows, "run") as run, self.assertRaises(SystemExit):
                workflows.main(["--transfer297", "--assist", "--domain-bases", "--profile", roles.PROFILE,
                                "--output", str(target)])
            run.assert_not_called()
            self.assertFalse(target.exists())
            with self.assertRaisesRegex(ValueError, "prepare --dataset trial --profile roles-v1"):
                datasets.validate("trial", expected_profile=roles.PROFILE)
            with self.assertRaisesRegex(ValueError, "original --profile"):
                datasets.validate("trial")

    def test_no_implicit_plan_routing(self):
        for extra in ([], ["--transfer297"], ["--domain-bases", "--transfer294"],
                      ["--transfer297", "--domain-bases", "--thinking", "on"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exit_code:
                workflows.main(["--assist", "--profile", roles.PROFILE, *extra])
            self.assertEqual(exit_code.exception.code, 2)
