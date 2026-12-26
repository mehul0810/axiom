"""CPU probes for prompt-only composition, signature fallback and AST checks."""
import unittest
from unittest.mock import patch

from model.nano21 import coding


class CodingTests(unittest.TestCase):
    def program(self, prompt, body):
        choice = coding.propose(prompt)
        self.assertIsNotNone(choice, prompt)
        label, answer = choice
        self.assertEqual(label, "program", prompt)
        self.assertEqual(answer.split("\n", 1)[1], "    " + body, prompt)
        self.assertTrue(coding.valid(answer, answer.splitlines()[0]))

    def test_direct_language_and_nested_descriptions(self):
        self.program("Write a Python function with signature def clean(text): that first trims whitespace "
                     "at the beginning and end of the string and then reverses the remaining characters. "
                     "Return the new string.", "result = text.strip()\n    return result[::-1]")
        self.program("I need a Python implementation of earnings(entries). "
                     "Return the sum of squares of positive integers.",
                     "result = [v for v in entries if v > 0]\n    result = [v ** 2 for v in result]\n    return sum(result)")
        self.program("Define rotated(items, k). Rotate left by k, then reverse the list.",
                     "result = items[k % len(items):] + items[:k % len(items)] if items else []\n    return result[::-1]")
        self.program("Please implement rating(v: int) -> int in Python. Double v, then add 1.",
                     "result = v * 2\n    return result + 1")
        self.program("Write a Python helper named measure(word, fragment): count occurrences of fragment.",
                     "return word.count(fragment)")

    def test_parameter_order_boundaries_and_operations(self):
        self.program("Define gap(first, second). Subtract first from second.", "return second - first")
        self.program("Define gap(first, second). Subtract second from first.", "return first - second")
        self.program("Implement tally(scores, boundary). Keep values at least boundary, then count them.",
                     "result = [v for v in scores if v >= boundary]\n    return len(result)")
        self.program("Implement tally(scores, boundary). Keep values above boundary, then count them.",
                     "result = [v for v in scores if v > boundary]\n    return len(result)")
        self.program("Implement net(numbers): remove duplicates before taking absolute values.",
                     "result = list(dict.fromkeys(numbers))\n    return [abs(v) for v in result]")
        self.program("Implement net(numbers): remove duplicates after taking absolute values.",
                     "result = [abs(v) for v in numbers]\n    return list(dict.fromkeys(result))")

    def test_requested_result_type_must_match_operation_annotation_and_examples(self):
        for q in ("Implement f(x: int): square x and return a string.",
                  "Implement f(x): square x and then return a string.",
                  "Implement f(x): increment x. Finally, return a string.",
                  "Implement f(x: int) -> int: square x. Return the final list.",
                  "Implement f(x): square x; return a boolean.\nassert f(2) == 4",
                  "Implement f(x): reverse the string, return an integer.",
                  "Implement f(x): negate it. Return a list of integers."):
            with self.subTest(q=q):
                self.assertIsNone(coding.propose(q))
        self.program("Implement f(x: int): square x and return an integer.", "return x ** 2")
        self.program("Implement f(x): square x, then return an integer.", "return x ** 2")
        self.program("Implement f(x): reverse the string. Return a string.", "return x[::-1]")

    def test_original_argument_references_follow_the_composition_boundaries(self):
        for sep in ("; ", ". ", ", ", " and ", " then ", ". Next, ", " followed by ",
                    ". Finally, ", " and lastly ", " before ", " afterward "):
            for term in ("x", "X", "the supplied input"):
                with self.subTest(sep=sep, term=term):
                    self.assertIsNone(coding.propose(f"Implement f(x): increment x{sep}square {term}."))
        self.assertIsNone(coding.propose("Implement f(x): square x after incrementing x."))
        self.assertIsNone(coding.propose("Implement f(value): increment value; square value."))
        self.program("Implement f(x): increment x. Finally, square it.", "result = x + 1\n    return result ** 2")

    def test_examples_check_every_literal_and_identify_unique_chain(self):
        prompt = ("Implement change(x) from these examples:\nassert change(2) == 5\n"
                  "assert change(0) == 1\nassert change(-4) == -7")
        self.program(prompt, "result = x * 2\n    return result + 1")
        self.assertIsNone(coding.propose(prompt.replace("-7", "0")))
        self.assertIsNone(coding.propose(prompt.replace("assert change(0)", "assert other(0)")))
        self.assertIsNone(coding.propose(prompt.replace("change(-4)", "change(call())")))
        self.assertIsNone(coding.propose(prompt.replace("change(-4)", "change(0)")))
        self.assertIsNone(coding.propose(prompt.replace("5", "True")))
        self.assertIsNone(coding.propose(prompt.replace("from these examples", "to double each number")))
        self.assertIsNone(coding.propose(prompt + " # subtract one"))
        self.assertIsNone(coding.propose(prompt + "\nassert change(1) == 42"))
        # Both absolute value and identity-like operations agree on positive values.
        self.assertIsNone(coding.propose("Implement sample(n) from tests:\n"
                                         "assert sample(1)==1\nassert sample(2)==2\nassert sample(3)==3"))
        self.program('def loud(s):\n    """\n    >>> loud("abc")\n    "ABC"\n'
                     '    >>> loud("d")\n    "D"\n    >>> loud("aB")\n    "AB"\n    """',
                     "return s.upper()")

    def test_only_the_supplied_header_is_preserved(self):
        self.assertEqual(coding.propose("Can you implement totalAbove(xs: list[int], minimum: int) -> int? "
                                        "Combine the adjustments that clear the minimum."),
                         ("header", "def totalAbove(xs: list[int], minimum: int) -> int:"))
        self.assertEqual(coding.propose("Write median3(a, b, c) in Python. Find the middle value."),
                         ("header", "def median3(a, b, c):"))
        with patch.object(coding.ops, "apply", side_effect=AssertionError("Not a literal example")):
            for q in ("Explain pair(a, b).", "Implement t(a=run()): do something.",
                      "Implement f(x: Evil) -> int: double it.", "Define f(a, a): sum them.",
                      "def myfn(s) -> Evil: reverse the string.", "Implement f(x): sort it unless empty.",
                      "Implement f(x): double it. Then implement second(x).", "Define class(x): add one.",
                      "Implement f(x): do not double it.", "Implement f(x). Add one, then multiply x by two.",
                      "def f(s):\n    return s[::-1]", "Define f(s: str) -> int: square it.", "Implement f(x): double it. # except zero",
                      "Implement f(x): double it.\nassert f(3) == callback()", "Write f(x) in PHP. Triple it.",
                      "Implement f(x): double it." + " " * 2048):
                with self.subTest(q=q[:80]):
                    self.assertIsNone(coding.propose(q))

    def test_output_must_be_a_single_pure_function_with_the_right_names(self):
        header = "def worker(values):"
        self.assertTrue(coding.valid(header + "\n    return sum(values)", header))
        for answer in ("def worker(value):\n    return sum(value)", "def wrong(values):\n    return sum(values)",
                       header + "\n    return sum(values)\nprint(1)", header + "\n    return 1\n    return 2",
                       header + "\n    return unknown", header + "\n    return [v for v in v]",
                       header + "\n    return [v for v in values] + [v]", header + "\n    return sum",
                       header + "\n    return values.lower", header + "\n    return values.__class__",
                       header + "\n    return values.pop()", header + "\n    import os\n    return 1",
                       header + "\n    return (lambda: 0)()", header + "\n    return eval(values)",
                       header + "\n    return 10**50", header + "\n    return worker(values)",
                       header + "\n    return sum(values)\n    print(values)", None):
            with self.subTest(answer=answer):
                self.assertFalse(coding.valid(answer, header))
