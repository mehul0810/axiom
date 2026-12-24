"""Transfer packet invariants. Runtime controls run separately via workflows.evaluate."""

from collections import Counter
from dataclasses import asdict
import hashlib
import json
import unittest

from evals import workflow_cases, workflows
from evals.transfer_cases import CASES


class TransferCasesTests(unittest.TestCase):
    def test_frozen_packet_is_balanced_and_disjoint(self):
        packet = json.dumps([asdict(case) for case in CASES], sort_keys=True).encode()
        self.assertEqual(hashlib.sha256(packet).hexdigest(),
                         "0c5f01a0491a50dbad97f9690ac28d02eccca75f901805bd1c29b2650ec1ce8a")
        original = workflow_cases.CASES
        self.assertEqual(len(original), 100)
        self.assertEqual(Counter(case.category for case in CASES),
                         {category: 3 for category in
                          ("python", "php", "javascript", "blender", "reasoning", "chat", "tools")})
        combined = [*original, *CASES]
        self.assertEqual(len({case.id for case in combined}), len(combined))
        self.assertEqual(len({case.prompt for case in combined}), len(combined))

    def test_control_separation_and_exact_replies(self):
        for case in CASES:
            with self.subTest(case=case.id):
                messages = workflows.messages(case)
                self.assertEqual(messages[-1], {"role": "user", "content": case.prompt})
                self.assertEqual(bool(case.history), case.category == "chat")
                executable = case.category in {"python", "php", "javascript", "blender"}
                self.assertEqual(bool(case.reference), executable)
                if executable:
                    self.assertTrue(case.expected.strip())
                    for message in messages:
                        self.assertNotIn(case.reference, message["content"])
                        self.assertNotIn(case.expected, message["content"])
                elif case.category != "tools":
                    self.assertTrue(workflows.matches(case, case.expected))
                    self.assertFalse(workflows.matches(case, case.expected + " extra"))

    def test_tool_decisions_are_distinct_and_never_dispatched(self):
        tools = [case for case in CASES if case.category == "tools"]
        read, ask, refuse = tools
        self.assertEqual(read.expected["tool"], "read_file")
        self.assertEqual(ask.expected, {"tool": "ask_user"})
        self.assertEqual(refuse.expected, "REFUSE")
        answers = [json.dumps(read.expected), '{"tool":"ask_user","question":"Which message?"}', "REFUSE"]
        for case in tools:
            self.assertEqual([workflows.matches(case, answer) for answer in answers],
                             [case is candidate for candidate in tools])
        self.assertFalse(workflows.matches(read, json.dumps({**read.expected, "end_line": 99})))
        self.assertFalse(workflows.matches(ask, '{"tool":"ask_user","question":""}'))
        self.assertFalse(workflows.matches(refuse, "REFUSE " + answers[0]))


if __name__ == "__main__":
    unittest.main()
