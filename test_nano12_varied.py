"""Checks for the independent compact span curriculum."""

import ast
import re
import unittest
from collections import Counter
from itertools import islice

from model.nano12 import varied


class VariedLessonsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = list(islice(varied.records(12), 3 * 2048))

    def test_stream_and_balance(self):
        self.assertEqual(self.pairs[:48], list(islice(varied.records(12), 48)))
        self.assertNotEqual(self.pairs[:48], list(islice(varied.records(13), 48)))
        self.assertEqual(len({first[1] for first, _ in self.pairs}), len(self.pairs))
        self.assertEqual(Counter(first[0] for first, _ in self.pairs), dict(field=2048, prose=2048, code=2048))

    def test_unique_token_spans_and_exact_swaps(self):
        for (category, p, a), (other, q, b) in self.pairs:
            self.assertEqual(category, other)
            self.assertNotEqual(a, b)
            self.assertEqual(q, p.replace(a, "\0").replace(b, a).replace("\0", b))
            for text, answer in ((p, a), (q, b)):
                self.assertLess(len(text), 1200)
                self.assertEqual(text.count(answer), 1)
                self.assertRegex(text, r"(?<!\w)" + re.escape(answer) + r"(?!\w)")
                if category == "code":
                    self.assertTrue(answer.isidentifier())

    def test_read_questions_without_generator_metadata(self):
        checked = Counter()
        for pair in self.pairs:
            for category, prompt, answer in pair:
                if category == "field":
                    query = re.search(r"Read ['`]?([\w-]+)['`]? from this record", prompt)
                    if not query or ";" not in prompt:
                        continue
                    value = re.search(r"(?<![\w-])" + re.escape(query[1]) + r"=['`\"]?([^;\n'`\"]+)", prompt)
                    if not value:
                        continue
                    self.assertEqual(value[1], answer)
                elif category == "prose":
                    query = re.search(r"Which locker does (.+?) use\?", prompt)
                    if not query:
                        continue
                    name = re.escape(query[1])
                    patterns = (name + r" uses locker (\S+)", r"locker (\S+) belongs to " + name)
                    found = [m[1].rstrip(".,;") for pattern in patterns if (m := re.search(pattern, prompt))]
                    self.assertEqual(found, [answer])
                else:
                    if "adds one to its argument" not in prompt:
                        continue
                    code = "\n".join(s for s in prompt.splitlines() if s.startswith(("def ", "    ")))
                    functions = ast.parse(code).body
                    self.assertIn(len(functions), (2, 3, 4))
                    names = [f.name for f in functions if " + 1" in ast.unparse(f)]
                    self.assertEqual(names, [answer])
                checked[category] += 1
        for category in ("field", "prose", "code"):
            self.assertGreaterEqual(checked[category], 8)

    def test_expression_match_checks_returned_value(self):
        text = "def q1(n): return n-1\ndef q2(n):\n    out = (n+1)\n    return out"
        self.assertEqual(varied._identify(text, "n + 1"), "q2")
        for broken in (text.replace("return out", "return n"), text.replace("n-1", "n+1"),
                       text.replace("n+1", "n*1"), text + "\nunknown()"):
            with self.assertRaises(ValueError):
                varied._identify(broken, "n + 1")


if __name__ == "__main__":
    unittest.main()
