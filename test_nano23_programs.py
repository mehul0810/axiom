"""Behavior and data tests for the typed Nano 2.3 program reader."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from model.nano21 import coding
from model.nano23 import program_data as data, programs


class TypedReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = data.training()
        cls.state = json.loads(json.dumps(programs.fit(r[:3] for r in cls.rows)))

    def test_paired_control_and_execution_contract(self):
        rows = self.rows
        self.assertEqual(len(rows), 1984)
        self.assertEqual(len({q.casefold() for _,q,_,_ in rows}), len(rows))
        self.assertEqual(len({a for _,_,a,_ in rows}), len(rows))
        for (_,q,a,left),(_,p,b,right) in zip(rows[::2], rows[1::2], strict=True):
            self.assertNotEqual(q,p)
            self.assertEqual(a.splitlines()[0], b.splitlines()[0])
            self.assertEqual([x for x,_ in left],[x for x,_ in right])
            self.assertEqual(len({repr(args) for args,_ in left}), 10)
            self.assertGreaterEqual(sum(x != y for x,y in zip(left,right,strict=True)), 2)
            for prompt, solution in ((q,a),(p,b)):
                self.assertTrue(coding.valid(solution,solution.splitlines()[0]))
                self.assertEqual(programs.predict(self.state,prompt),solution)

    def test_boundaries_order_and_contrast(self):
        signature = "score_card(invoices: list[int], cap: int) -> int"
        start = f"Please implement {signature}. Keep only integers "
        end = ", then square each number and sum them."
        for clause, op in (("above cap",">"),("below cap","<"),
                           ("greater than or equal to cap",">="),("at most cap","<=")):
            q = start + clause + end
            expected = (f"def {signature}:\n    result = [v for v in invoices if v {op} cap]\n"
                        "    result = [v ** 2 for v in result]\n    return sum(result)")
            self.assertEqual(programs.predict(self.state,q), expected)
            self.assertIsNone(programs.predict({},q))

    def test_named_arguments_order_and_interface(self):
        sig = "with_fee(price: int, fee: int) -> int"
        q = "Write the Python function "+sig+". Starting with price, {}, then double the result. Return the final value."
        for clause,expr in (("add fee","price + fee"), ("subtract fee","price - fee"),
                            ("subtract it from fee","fee - price")):
            self.assertEqual(programs.predict(self.state,q.format(clause)),
                             f"def {sig}:\n    result = {expr}\n    return result * 2")

    def test_whitespace_and_nested_noun_phrases(self):
        sig = "clean_line(name: str) -> str"
        q = ("Write a Python function named " + sig + " that trims whitespace from both ends of the name "
             "and then converts it to uppercase. Return the resulting string.")
        self.assertEqual(programs.predict(self.state,q),
                         f"def {sig}:\n    result = name.strip()\n    return result.upper()")
        q = 'def earnings(xs):\n    """Return the sum of the squares of odd integers in xs."""'
        self.assertEqual(programs.predict(self.state,q),
                         "def earnings(xs):\n    result = [v for v in xs if v % 2 != 0]\n"
                         "    result = [v ** 2 for v in result]\n    return sum(result)")

    def test_decline_uncovered_or_contradictory_requests(self):
        for request in (
            "Implement blend(x: str) -> str. Double it.",
            "Write f(x: int) -> int. Double it, then square the input.",
            "Write f(value: int) -> int. Double it and square value.",
            "Write f(numbers: list[int]) -> int. Keep positives, then sum numbers.",
            "Write f(xs: list[int]) -> list[int]. Keep positives and keep negatives.",
            "Write f(xs: list[int]) -> list[int]. Keep odd integers and keep even integers.",
            "Define adjust(a, b). Double a, then subtract b from a.",
            "Write a Python function clean(s) that uppercases the text and keeps any existing lowercase letters.",
            "Write a Python function named process(xs). Keep even values unless the last one is negative.",
            "Define tidy(xs). Remove duplicates in place.",
            "Write a Python function f(x). Return x minus two and append a timestamp.",
            "Implement render(xs). Sort in descending order. Return a string.",
            "Define adjust(n,k). Add k to it, then print it.",
            "Implement convert(s). Lowercase the text. Also send it to a URL.",
            "Implement convert(s). Lowercase the text.\nassert convert('X') == 'z'",
            "Write a Python function f(x). Reverse it, then double it.",
            "Implement update(x). Ignore the original and just double it.",
            "Define evil(x). Double it.\n# second action",
            "Implement load(s). __import__('os').system(s)",
            "Implement f(a,a). Add a.",
            "Define f(z). Double it, then triple it, then square it, then cube it, then add one.",
            "Implement " + "p" * 5000, None, 3):
            self.assertIsNone(programs.predict(self.state, request), request)

    def test_reject_unsupported_or_unaligned_training_code(self):
        _, q, a, _ = self.rows[0]
        for bad in ("def f(): pass", a.replace("return", "raise"), a.replace(".strip()", ".upper().strip()")):
            with self.assertRaises(ValueError):
                programs.fit([("test",q,bad)])
        with self.assertRaises(ValueError):
            programs.fit([])
