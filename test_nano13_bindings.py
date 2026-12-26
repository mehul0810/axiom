"""Bounded structural and independent readback checks for the lookup stream."""

from collections import Counter
from itertools import islice
import random
import re
import unittest
from unittest.mock import patch

from model.nano13 import bindings


TOKEN = re.compile(r"\w+|[^\w\s]")


class BindingTests(unittest.TestCase):
    def test_local_reproducible_streams(self):
        state = random.getstate()
        first = list(islice(bindings.records(123), 100))
        self.assertEqual(first, list(islice(bindings.records(123), 100)))
        self.assertNotEqual(first, list(islice(bindings.records(124), 100)))
        self.assertEqual(state, random.getstate())

    def test_pairs_have_one_intervention_and_exact_token_spans(self):
        seen = set()
        modes = Counter()
        for i, pair in enumerate(islice(bindings.records(13), 2000)):
            (category, p, a), (other, q, b) = pair
            self.assertEqual(category, ("record", "note")[i % 2])
            self.assertEqual(other, category)
            self.assertNotEqual(a, b)
            self.assertNotEqual(p, q)
            seen.add(pair)
            for _, prompt, answer in pair:
                spans = [m.span() for m in TOKEN.finditer(prompt)]
                self.assertLess(len(spans), 192)
                self.assertTrue(1 <= len(TOKEN.findall(answer)) <= 12)
                start = prompt.index(answer)
                self.assertEqual(prompt.find(answer, start + 1), -1)
                self.assertIn(start, {s for s, _ in spans})
                self.assertIn(start + len(answer), {e for _, e in spans})
            if p.replace(a, "\0") == q.replace(b, "\0"):
                modes[category, "value"] += 1
            else:
                modes[category, "key"] += 1
                self.assertIn(b, p)
                self.assertIn(a, q)
                left, right = TOKEN.findall(p), TOKEN.findall(q)
                self.assertEqual(len(left), len(right))
                changes = [(x, y) for x, y in zip(left, right) if x != y]
                self.assertEqual(len(changes), 1)
                old, new = changes[0]
                self.assertIn(old, right)
                self.assertIn(new, left)
        self.assertGreaterEqual(len(seen), 1990)
        for category in ("record", "note"):
            for mode in ("value", "key"):
                self.assertGreater(modes[category, mode], 350)

    def test_independent_readback_from_tables_and_prose(self):
        # Read the rendered prompts without using the generator's row templates.
        table = re.compile(r"Give me the (tag|alias|code|label) for (\w+)\.")
        note = re.compile(r"Where did (\w+) wait\?")
        coverage = Counter()
        for pair in islice(bindings.records(85), 1800):
            for _, prompt, answer in pair:
                match = table.search(prompt)
                if match:
                    field, name = match.groups()
                    rows = table.sub("", prompt).strip().splitlines()
                    split = re.compile(r"\t|,| \| |  ").split
                    header = split(rows[0])
                    data = [dict(zip(header, split(row))) for row in rows[1:]]
                    key = "team" if "team" in header else "person"
                    self.assertEqual([r[field] for r in data if r[key] == name], [answer])
                    coverage["table", match.start() == 0] += 1
                match = note.search(prompt)
                if match:
                    body = note.sub("", prompt).strip()
                    rows = body.removeprefix("After lunch, ").removesuffix(".").split(", while ")
                    self.assertEqual(len(rows), 2)
                    self.assertEqual(dict(row.split(" waited at ") for row in rows)[match[1]], answer)
                    coverage["note", match.start() == 0] += 1
        for family in ("note", "table"):
            for first in (True, False):
                self.assertGreater(coverage[family, first], 10)

    def test_varied_copy_targets_and_formats(self):
        types = Counter()
        for (category, prompt, answer), _ in islice(bindings.records(7), 1200):
            types["unicode"] += not answer.isascii()
            types["short"] += len(answer) <= 3
            types["phrase"] += len(answer.split()) >= 3
            types["id"] += bool(re.search(r"[-_./:+#]\d{3}", answer))
            types["upper"] += answer.isupper()
            types["lower"] += answer.islower()
            types["log"] += "[info]" in prompt or "DEBUG" in prompt
            types["copy"] += prompt.startswith(("Copy exactly:", "Repeat "))
        for kind, count in types.items():
            self.assertGreater(count, 8, kind)

    def test_multiword_values_may_contain_binding_words(self):
        log = bindings._Form('{k}="{v}"', "Read {k}.", "  ", "[info] ")
        text = '[info] NODE="a change of plans"  TRACE="the last train home"'
        self.assertEqual(bindings._read(log, text), {"NODE": "a change of plans", "TRACE": "the last train home"})
        prose = bindings._Form("“{v}” for {k}", "Which label goes with {k}?", ", ", "I wrote down ", ".")
        text = "I wrote down “notes for Friday” for Robin, “tea” for Finch."
        self.assertEqual(bindings._read(prose, text), {"Robin": "notes for Friday", "Finch": "tea"})

    def test_invalid_rows_and_answers(self):
        form = bindings._Form("<{k}>{v}</{k}>", "{k}?", "\n", "<entry>\n", "\n</entry>")
        for body in ("<a>1</b>", "<a>1</a>\n<a>2</a>", "missing", "<a></a>"):
            with self.assertRaises(ValueError):
                bindings._read(form, "<entry>\n" + body + "\n</entry>")
        with self.assertRaises(ValueError):
            bindings._read(form, "<a>1</a>")
        for prompt, answer in (
            ("empty", ""), ("missing", "absent"), ("aba aba", "aba"), ("aaa", "aa"),
            ("pre_token", "token"), ("value42", "value"), ("雪茶", "雪"), (" x ", " x"),
            ("x " * 191 + "y", "y"), ("a " * 12 + "b", "a " * 12 + "b"),
        ):
            with self.subTest(answer=answer), self.assertRaises(bindings._Resample):
                bindings._validate(prompt, answer)
        bindings._validate("x " * 190 + "y", "y")
        bindings._validate("a " * 11 + "b", "a " * 11 + "b")

    def test_sampling_is_bounded_and_parser_errors_surface(self):
        with patch.object(bindings, "_pair", side_effect=bindings._Resample("collision")) as draw:
            with self.assertRaises(RuntimeError):
                next(bindings.records(1))
            self.assertEqual(draw.call_count, 32)
        with patch.object(bindings, "_read", side_effect=ValueError("invalid layout")):
            with self.assertRaisesRegex(ValueError, "invalid layout"):
                next(bindings.records(1))


if __name__ == "__main__":
    unittest.main()
