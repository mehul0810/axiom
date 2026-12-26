"""CPU checks for isolated instruction and no-dispatch tool lessons."""
import json
from collections import Counter
from random import Random
import re
import unittest
from unittest.mock import patch

from axiom_tools import parse_tool_call
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import normal
from model.nano21 import instructions as data


class Nano21Instructions(unittest.TestCase):
    def test_full_build(self):
        # Reject one half of the first contrast. The other half must go too.
        trial = list(data._notice(Random("nano21-instruction-True"), True))
        rejected = normal(trial[1][0])

        class Filter:
            @staticmethod
            def matches(text):
                return normal(text) == rejected

        with patch("axiom_tools.execute_tool", side_effect=AssertionError("unexpected dispatch")):
            train, dev = data.build(Filter())
        tok = Tokenizer()
        seen = set()
        targets = Counter()
        longest = Counter()
        for rows in (train, dev):
            for left, right in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(left[0], right[0])
                self.assertNotEqual(left[2], right[2])
                for kind, prompt, answer in (left, right):
                    self.assertNotIn(normal(prompt), seen)
                    seen.add(normal(prompt))
                    n = len(tok.encode(answer))
                    self.assertLessEqual(n + len(tok.encode(prompt)) + 4, 512)
                    if rows is train:
                        targets[kind] += n + 1
                        longest[kind] = max(longest[kind], n)
                    if kind == "tool":
                        self.assertEqual(json.loads(answer), parse_tool_call(answer))
        self.assertFalse(seen.intersection(normal(q) for q, _ in trial))
        self.assertEqual(Counter(k for k, _, _ in dev), {"instruction": 128, "tool": 64})
        self.assertGreaterEqual(targets["instruction"], 405_000)
        self.assertGreaterEqual(targets["tool"], 106_000)
        self.assertGreater(longest["instruction"], 100)

    def test_disjoint_names_and_lexical_pools(self):
        for pool in (data._PEOPLE, data._OBJECTS, data._WORDS):
            train, dev = (x.casefold().split() for x in pool)
            self.assertTrue(set(train).isdisjoint(dev))
            for part in (train, dev):
                self.assertEqual(len(set(part)), len(part))
        with self.assertRaisesRegex(ValueError, "Insufficient screened"):
            data.build(type("RejectAll", (), {"matches": lambda self, s: True})())

    def test_permission_changes_the_tool(self):
        for dev in (False, True):
            rng = Random(63)
            for _ in range(20):
                approved, pending = data._save(rng, dev)
                proposal = parse_tool_call(approved[1])
                self.assertEqual(proposal["tool"], "save_script")
                self.assertIn(proposal["path"], approved[0])
                self.assertEqual(approved[0].splitlines()[-1], proposal["content"])
                question = parse_tool_call(pending[1])
                self.assertEqual(question["tool"], "ask_user")
                self.assertIn(proposal["path"], question["question"])
                self.assertNotIn("content", question)
        with patch.object(data, "parse_tool_call", return_value=None):
            with self.assertRaisesRegex(ValueError, "schema"):
                next(data._file(Random(0), False))

    def test_threshold_and_direction(self):
        for dev in (False, True):
            rng = Random(200)
            for _ in range(15):
                for high, (prompt, answer) in zip((True, False), data._inventory(rng, dev), strict=True):
                    pairs = re.findall(r"(\d+) ([a-z]+)", prompt.split(".")[0])
                    self.assertEqual(len(pairs), 6)
                    limit = int(re.search(r"at (?:least|most) (\d+)", prompt)[1])
                    keep = [(int(n), word) for n, word in pairs
                            if (int(n) - limit) * (1 if high else -1) >= 0]
                    self.assertEqual(answer.splitlines(), [f"- {n} {w}" for n, w in sorted(keep, reverse=True)])
                for q, a in data._cleanup(rng, dev):
                    separator = re.search(r'using "([^"]+)"', q)[1]
                    words = set(q.splitlines()[-1].casefold().split())
                    expected = separator.join(sorted(words, reverse="Z to A" in q))
                    self.assertEqual(a, expected.upper() if "uppercase" in q else expected)

    def test_copy_and_reorder(self):
        for dev in (False, True):
            for q, a in data._briefing(Random(5), dev):
                selected = [json.loads(line) for line in a.splitlines()]
                self.assertEqual(len(selected), 2)
                self.assertLess(q.index(selected[0]), q.index(selected[1]))
                for line in selected:
                    self.assertIn(line.split()[0], q[q.rindex("office on"):])
            for q, a in data._schedule(Random(19), dev):
                source = re.findall(r"(\w+) will be in the (\w+ Room) at (\d+:00)\.", q)
                expected = sorted(source, key=lambda row: row[2], reverse="latest to earliest" in q)
                lines = [f"{i}. {clock} | {name} | {room}"
                         for i, (name, room, clock) in enumerate(expected, 1)]
                self.assertGreaterEqual(len(lines), 3)
                self.assertEqual(lines, a.splitlines())
