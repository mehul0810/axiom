"""Read back the function lessons from rendered prompts without running them."""

import ast
from collections import Counter
from itertools import islice
import random
import re
import unittest

from model.nano13 import functions


_HEADER = re.compile(r"^(?:def|function|const|fn|func|Function) (\w+)", re.M)
_PIECE = re.compile(r"\w+|[^\w\s]")
_EXPRESSION = re.compile(r'\$?\w+\s*[+*-]\s*\d+|"\w+"')
_OPERATORS = {
    "adds one": "+1", "subtracts one": "-1", "doubles": "*2", "triples": "*3",
    "adds five": "+5", "subtracts seven": "-7", "multiplies by ten": "*10",
}


def _read(prompt):
    """Use only the question and declaration boundaries visible to a reader."""
    lines = prompt.splitlines()
    first = lines[0].startswith(("What ", "Which ", "Name ", "Find ", "Give ", "Copy ", "Where ", "Function name?"))
    question = lines.pop(0 if first else -1)
    source = "\n".join(line for line in lines if not line.startswith("```"))
    parts = _HEADER.split(source)
    definitions = list(zip(parts[1::2], parts[2::2]))
    if source.startswith("def ") and not source.endswith("\nend"):
        names = [f.name for f in ast.parse(source).body]
        if names != [name for name, _ in definitions]:
            raise ValueError("Unexpected Python declaration")
    arg = re.search(r"(?:takes|parameter|named|accepting) `?(\$?\w+)", question)
    expr = _EXPRESSION.search(question)
    if len(definitions) == 1:
        mode = "single"
        answer = definitions[0][0]
    elif arg:
        mode = "argument"
        params = re.compile(r"(?:\(|takes )(\$?\w+)")
        answer, = (name for name, body in definitions if params.search(body)[1] == arg[1])
    elif expr:
        mode = "literal" if expr[0].startswith('"') else "expression"
        answer, = (name for name, body in definitions if _EXPRESSION.search(body)[0] == expr[0])
    else:
        mode = "operation"
        suffix, = (symbol for text, symbol in _OPERATORS.items() if text in question)
        answer, = (name for name, body in definitions
                   if _EXPRESSION.search(body)[0].replace(" ", "").endswith(suffix))
    return answer, source, mode, first


class FunctionTests(unittest.TestCase):
    def test_seed_is_local_and_reproducible(self):
        state = random.getstate()
        sample = list(islice(functions.records(37), 120))
        self.assertEqual(sample, list(islice(functions.records(37), 120)))
        self.assertNotEqual(sample, list(islice(functions.records(38), 120)))
        self.assertEqual(state, random.getstate())

    def test_readback_and_interventions(self):
        coverage = Counter()
        languages = set()
        for pair in islice(functions.records(105), 1500):
            (kind, p, a), (other, q, b) = pair
            self.assertEqual((kind, other), ("function", "function"))
            self.assertNotEqual(a, b)
            sources = []
            for _, prompt, answer in pair:
                self.assertLessEqual(len(_PIECE.findall(prompt)), 256)
                self.assertRegex(answer, r"^[a-zA-Z_]\w*$")
                self.assertEqual(prompt.find(answer, prompt.index(answer) + 1), -1)
                self.assertIn(answer, _PIECE.findall(prompt))
                actual, source, mode, first = _read(prompt)
                self.assertEqual(actual, answer)
                sources.append(source)
                coverage[mode, first] += 1
                languages.update(re.findall(r"```(\w+)", prompt))
                coverage["prose"] += source.startswith("Function ")
            if sources[0] == sources[1]:
                coverage["question"] += 1
                self.assertNotEqual(p, q)
            else:
                coverage["rename"] += 1
                self.assertEqual(p.replace(a, "#"), q.replace(b, "#"))
        for kind in ("single", "argument", "expression", "literal", "operation"):
            for first in (True, False):
                self.assertGreater(coverage[kind, first], 100)
        for kind in ("question", "rename", "prose"):
            self.assertGreater(coverage[kind], 100)
        self.assertTrue({"python", "javascript", "php", "go", "ruby", "rust"} <= languages)

    def test_reject_malformed_ambiguous_and_missing_matches(self):
        form = "def {name}({arg}): return {expr}"
        defs = ["def a(x): return x+1", "def b(x): return x+2"]
        for field, key in (("arg", "x"), ("expr", "x+3"), (None, None)):
            with self.assertRaises(ValueError):
                functions._identify(form, defs, field, key)
        with self.assertRaises(ValueError):
            functions._identify(form, defs + ["def c():"], "expr", "x+1")


if __name__ == "__main__":
    unittest.main()
