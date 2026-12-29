"""Offline packet invariants independent of model availability."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evals import open_public as bench


class RuntimePacketTests(unittest.TestCase):
    def test_oversized_prompt_is_rejected_without_truncation(self):
        tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **kw: [1] * bench.CONTEXT)
        with self.assertRaisesRegex(ValueError, "shared budget"):
            list(bench.prompts_for(tokenizer, [dict(id="one", prompt="hello")]))

    def test_grade_rejects_missing_reordered_or_unfinished_answers(self):
        cases = [dict(id=x, prompt=x, suite="gsm8k") for x in ("one", "two")]
        rows = [dict(id=c["id"], finish_reason="stop", answer="42") for c in cases]
        with patch.object(bench.public.SUITES["gsm8k"], "grade", return_value=True):
            for bad in (rows[:1], rows[::-1], [rows[0], rows[0]],
                        [rows[0], dict(rows[1], finish_reason=None)]):
                with self.assertRaises(ValueError):
                    bench.public.grade(cases, bad)
            self.assertEqual(bench.public.grade(cases, rows)["gsm8k"], 2)
