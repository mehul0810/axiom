"""Independent readback and coverage checks for short literal copying."""

from collections import Counter
from itertools import islice
import random
import re
import unittest
from unittest.mock import patch

from model.nano13 import short


TOKEN = re.compile(r"\w+|[^\w\s]")
CHOICE = re.compile(
    r"(?:Copy the value for (\w+)\.|What is the value of (\w+)\?|Return just the (\w+) field\.|"
    r"Copy the (\w+) item\.|Return only the (\w+) entry\.|What is the (\w+) item\?)"
)
MARKED = re.compile(r'''"([^"]+)"|'([^']+)'|“([^”]+)”|`([^`]+)`|\[([^\]]+)\]|\(([^)]+)\)|<([^>]+)>|\{([^}]+)\}''')


def read(prompt):
    """Use the visible request and delimiters, without the generator's labels."""
    choice = CHOICE.search(prompt)
    if choice:
        rows = re.split(r" \| | ; |\n", CHOICE.sub("", prompt).strip())
        field = choice[choice.lastindex]
        if choice.lastindex <= 3:
            return "key", dict(re.split(r": | = | -> ", row, maxsplit=1) for row in rows)[field]
        return "ordinal", rows["first second third fourth".split().index(field)]
    marked = MARKED.search(prompt)
    if marked:
        return "marked", marked[marked.lastindex]
    body = re.sub(
        r"^(?:Repeat the following verbatim|Repeat exactly|Repeat|Echo without changing the case|Echo|"
        r"Copy this|Copy|Say|Reply with|Return only|Write exactly|Give me just this|Please echo this back|"
        r"Type this exactly as shown):?\s", "", prompt,
    )
    return "direct", body


class ShortTests(unittest.TestCase):
    def test_stream_is_reproducible_and_local(self):
        state = random.getstate()
        first = list(islice(short.records(6), 50))
        self.assertEqual(first, list(islice(short.records(6), 50)))
        self.assertNotEqual(first, list(islice(short.records(7), 50)))
        self.assertEqual(state, random.getstate())

    def test_rendered_answers_and_interventions(self):
        coverage = Counter()
        for pair in islice(short.records(931), 10_000):
            (_, p, a), (_, q, b) = pair
            self.assertNotEqual(a.casefold(), b.casefold())
            for category, prompt, answer in pair:
                self.assertEqual(category, "short")
                kind, actual = read(prompt)
                self.assertEqual(actual, answer, prompt)
                spans = [m.span() for m in TOKEN.finditer(prompt)]
                self.assertLessEqual(len(spans), 256)
                self.assertTrue(1 <= len(TOKEN.findall(answer)) <= 16)
                start = prompt.index(answer)
                self.assertEqual(prompt.find(answer, start + 1), -1)
                self.assertIn(start, {l for l, _ in spans})
                self.assertIn(start + len(answer), {r for _, r in spans})
                coverage[kind] += 1
                coverage["filename"] += answer.endswith((".txt", ".py", ".tar.gz"))
                coverage["punctuation"] += answer.endswith(("!", "?", "...", "++"))
                coverage["code"] += bool(re.search(r"[a-zA-Z].*\d", answer))
                coverage["mixed"] += bool(re.fullmatch(r"[a-z]+[A-Z][a-z]+", answer))
                coverage["unicode"] += not answer.isascii()
                coverage["initial"] += start == 0
                coverage["terminal"] += prompt.endswith(answer)
            if p.replace(a, "\0") != q.replace(b, "\0"):
                self.assertIn(a, q)
                self.assertIn(b, p)
                self.assertEqual(sum(x != y for x, y in zip(TOKEN.findall(p), TOKEN.findall(q))), 1)
                coverage[kind + " swap"] += 1
        for name in ("key", "ordinal", "key swap", "ordinal swap", "marked", "direct", "filename",
                     "punctuation", "code", "mixed", "unicode", "initial", "terminal"):
            self.assertGreater(coverage[name], 150, name)

    def test_resampling_is_bounded(self):
        with patch.object(short, "_values", return_value=["same"] * 5):
            with self.assertRaisesRegex(RuntimeError, "unambiguous"):
                next(short.records(4))


if __name__ == "__main__":
    unittest.main()
