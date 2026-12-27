"""The post-study observer can inspect but never change the scored answer."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evals import nano36_diagnosis as probe


class Diagnosis(unittest.TestCase):
    def test_counts_raw_text_changes_and_rejects_truncation(self):
        a,b = [{"answer":"a"}], [{"answer":" a"}]
        self.assertEqual(probe.changed(a,b),1)
        self.assertRaises(ValueError,probe.changed,a,[])

    def test_syntax_is_inspected_without_calling_generated_functions(self):
        before = "def process(values): return [3 * x if x else 2 for x in values]"
        after = "```python\ndef process(values): return [x % 3 for x in values]\n```"
        counts = probe.changes(before,after)
        self.assertEqual(counts,dict(added_modulo=1,dropped_multiply=1,dropped_conditional=1))
        self.assertEqual(probe.changes(before,"def bad("),dict(rejected=1))
        self.assertRaises(ValueError,probe.changes,"",after)

    def replay(self, observed, *, proposed=False, calls=1):
        first = [dict(answer=" elm",stopped=True,generation_tokens=2)]
        rows = [dict(prompt="Tree?",expected="oak")]
        original = lambda *args: ()
        net = SimpleNamespace(tok=None,propose=original)

        def inference(*args):
            for _ in range(calls):
                self.assertEqual(net.propose((),"elm"),())
            return observed,True,2

        reason = "proposed" if proposed else "parent_prefix"
        try:
            with (patch.object(probe,"explain",return_value=(reason,"oak")),
                  patch.object(probe.nano,"prompt_ids",return_value=[]),
                  patch.object(probe.nano,"generate_counted",side_effect=inference)):
                return probe.trace(None,net,rows,first)
        finally:
            self.assertIs(net.propose,original)

    def test_unaccepted_words_are_never_credited_to_the_model(self):
        result = self.replay(" elm")
        self.assertEqual(result,dict(decisions={"parent_prefix":1},recorded=0,raw_words=1,
                                     raw_only=1,recorded_only=0))

    def test_replay_must_match_actual_route_and_answer(self):
        self.assertRaisesRegex(ValueError,"disagree",self.replay," elm",proposed=True)
        self.assertRaisesRegex(ValueError,"Different answer",self.replay," oak")
        for calls in (0,2):
            self.assertRaisesRegex(ValueError,"one proposal",self.replay," elm",calls=calls)
