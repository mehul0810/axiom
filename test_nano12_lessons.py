"""Run with python -m unittest test_nano12_lessons from the project root."""

import ast
import json
import re
import unittest
from collections import Counter
from itertools import islice
from random import Random

from model.nano12 import lessons


class SpanLessonsTest(unittest.TestCase):
    def test_deterministic_and_balanced(self):
        sample = list(islice(lessons.records(12), 90))
        self.assertEqual(sample, list(islice(lessons.records(12), 90)))
        self.assertNotEqual(sample, list(islice(lessons.records(13), 90)))
        for i in range(0, len(sample), 3):
            self.assertEqual({first[0] for first, _ in sample[i:i+3]}, {"field", "prose", "code"})

    def test_swapped_spans(self):
        answers = []
        for first, second in islice(lessons.records(328), 1200):
            category, source, a = first
            other, swapped, b = second
            self.assertEqual(category, other)
            self.assertNotEqual(a, b)
            self.assertEqual(swapped, source.replace(a, "\0").replace(b, a).replace("\0", b))
            for _, text, answer in (first, second):
                self.assertLess(len(text), 1200)
                self.assertTrue(answer)
                self.assertEqual(answer.strip(), answer)
                self.assertEqual(text.count(answer), 1)
                start = text.index(answer)
                tokens = list(re.finditer(r"\w+|[^\w\s]", text))
                self.assertIn(start, {t.start() for t in tokens})
                self.assertIn(start + len(answer), {t.end() for t in tokens})
                if category == "code":
                    self.assertTrue(answer.isidentifier())
                else:
                    answers.append(answer)
        for pattern in (r"^0\d", r"[^\x00-\x7f]", r"\w+ \w+", r"[~+/@]", r"^[A-Za-z]+$"):
            self.assertTrue(any(re.search(pattern, a) for a in answers), pattern)

    def test_read_visible_examples_independently(self):
        # Decode the actual question and recompute an answer without the generator's readers.
        checked = Counter()
        for pair in islice(lessons.records(291), 1500):
            for category, prompt, answer in pair:
                if category == "field" and "{" in prompt:
                    key = re.search(r"Read the field '([^']+)'(?: for (\w+ \d+))?\.", prompt)
                    if key:
                        obj, _ = json.JSONDecoder().raw_decode(prompt[prompt.index("{"):])
                        if key[2]:
                            obj = obj[key[2]]
                        self.assertEqual(answer, obj[key[1]])
                        checked["field"] += 1
                if category == "prose" and "the departure time for" in prompt:
                    question = r"the departure time for ([^.?\n]+?)(?: in the message| as written)?[.?]"
                    person = re.escape(re.search(question, prompt)[1])
                    time = r"(\d\d:\d\d(?: UTC)?)"
                    patterns = (person + " leaves at " + time, "At " + time + ", " + person + " will depart",
                                "We expect " + person + " to leave at " + time)
                    matches = [m[1] for pattern in patterns if (m := re.search(pattern, prompt))]
                    self.assertEqual(matches, [answer])
                    checked["prose"] += 1
                if category == "code" and ("even numbers" in prompt or "divisible by two" in prompt):
                    code = "\n".join(s for s in prompt.splitlines() if s.startswith(("def ", "    ")))
                    functions = ast.parse(code).body
                    self.assertIn(len(functions), (2, 3, 4))
                    names = [f.name for f in functions if "if n % 2 == 0" in ast.unparse(f)]
                    self.assertEqual(names, [answer])
                    checked["code"] += 1
        for category in ("field", "prose", "code"):
            self.assertGreaterEqual(checked[category], 4)

    def test_invalid_pair_is_rejected(self):
        args = (Random(1), "field", "Copy Owner.", "Owner: Ren\nEditor: Sara", "Ren", "Sara")
        with self.assertRaises(ValueError):
            lessons._pair(*args, lambda text: text.split()[-1])  # wrong key
        with self.assertRaises(ValueError):
            lessons._pair(*args, lambda _: "Ren")  # stale after the swap
        with self.assertRaises(lessons._Collision):
            lessons._pair(*args[:3], "Ren Ren Sara", "Ren", "Sara", str)
        with self.assertRaises(lessons._Collision):
            lessons._pair(*args[:3], "Ren123 Sara", "Ren", "Sara", str)

    def test_invalid_python_is_rejected_by_structure(self):
        valid = "def read_first(items):\n    if not items:\n        return None\n    return items[0]\n"
        self.assertEqual(list(lessons._definitions(valid).values()), ["read_first"])
        for text in (valid.replace("[0]", "[3]"), valid + "unexpected()",
                     valid + valid.replace("read_first", "copy"), valid + valid.replace("[0]", "[-1]")):
            with self.assertRaises(ValueError):
                lessons._definitions(text)


if __name__ == "__main__":
    unittest.main()
