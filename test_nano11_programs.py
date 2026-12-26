"""Offline checks for Nano 1.1's program curriculum, using only authored templates."""
from collections import Counter
from itertools import islice
import random
import shutil
import unittest
from unittest.mock import patch

from model.nano.tokenizer import Tokenizer
from model.nano11 import programs


class ProgramTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("php") and shutil.which("node"), "requires PHP and Node")
    def test_all_languages_and_rules_have_working_examples(self):
        rng = random.Random(123)
        checks, snippets = [], []
        for lang in programs.LANGUAGES:
            for kind, (_, names) in programs.KINDS.items():
                catalog = programs.rules(rng, kind, lang)
                if kind == "numbers":
                    catalog.extend(programs.pipeline(rng, lang) for _ in range(24))
                for i, rule in enumerate(catalog):
                    f = programs.Function(lang, rule, f"exercise_{i}", rng.choice(names.split()),
                                          programs.inputs(rng, kind))
                    checks.append(f)
                    programs.execution(rng, f, snippets)
        programs.verify(checks, snippets)

    @unittest.skipUnless(shutil.which("php") and shutil.which("node"), "requires PHP and Node")
    def test_deterministic_records_have_varied_operations_and_fit_context(self):
        def sample():
            return list(islice(programs.records(1101), 900))
        rows = sample()
        self.assertEqual(rows, sample())
        categories = Counter()
        tokenizer = Tokenizer()
        for category, q, a in rows:
            self.assertTrue(q and a.strip())
            categories[category] += 1
            limit = 1900 if category == "retrieval" else 480
            self.assertLessEqual(len(tokenizer.encode(q)) + len(tokenizer.encode(a)) + 4, limit)
            if category == "retrieval":
                self.assertIn(a + "(", q)
                self.assertTrue(a.isidentifier())
        self.assertEqual(set(categories), {"execution", "retrieval", "implementation"})
        self.assertGreater(len({q for _, q, _ in rows}), 850)
        for token in ("<?php", "console.log(", "def ", "Fix this", "for ", "if ", "return "):
            self.assertTrue(any(token in q for _, q, _ in rows), token)

    def test_truthy_integer_does_not_substitute_for_boolean(self):
        rng = random.Random(2)
        rule = next(r for r in programs.rules(rng, "numbers", "Python") if r.verb == "has_repeat")
        f = programs.Function("Python", rule, "duplicate", "values", [[1, 1]])
        with patch.object(programs.subprocess, "run") as run:
            run.return_value.returncode = 0
            run.return_value.stderr = ""
            run.return_value.stdout = "[1]\n"
            with self.assertRaisesRegex(ValueError, "semantic mismatch"):
                programs.verify([f])

    def test_bad_output_and_interpreter_failures_stop_emission(self):
        for status, out, error in ((1, "", ""), (0, "1\n", "warning"), (0, "", "")):
            with patch.object(programs.subprocess, "run") as run:
                run.return_value.returncode = status
                run.return_value.stderr = error
                run.return_value.stdout = out
                with self.assertRaisesRegex(ValueError, "interpreter check failed"):
                    next(programs.records(1101))

    def test_printed_output_is_checked_exactly(self):
        with self.assertRaisesRegex(ValueError, "printed output mismatch"):
            programs.verify([], [("Python", "print(7)", "07")])
