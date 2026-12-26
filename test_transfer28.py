"""Independent answer key and structural checks for the paired assessment."""

from pathlib import Path
import re
import runpy
import unittest


def divide(total, parts):
    quotient, remainder = divmod(total, parts)
    if remainder:
        raise AssertionError("The division must be exact")
    return quotient


# Zero-based position of the requested quantity in the account, then
# a separate reconstruction of the arithmetic from the wording.
_KEY = (
    (1, 36 + 28), (2, 47 + 86), (0, 19 + 24), (2, 38 + 17),
    (0, 125 + 76), (0, 315 + 480), (2, 64 + 53), (1, 23 + 16),
    (1, 29 + 44), (1, 58 + 35), (0, 14 + 27), (2, 96 + 57),

    (1, 32 - 25), (0, 203 - 168), (1, 90 - 37), (1, 240 - 85),
    (2, 500 - 386), (0, 74 - 16), (0, 72 - 49), (0, 115 - 97),
    (2, 850 - 675), (2, 100 - 78), (1, 462 - 39), (1, 410 - 287),

    (0, 18 * 7), (0, 16 * 9), (2, 24 * 5), (1, 13 * 8),
    (1, 12 * 35), (0, 14 * 17), (2, 27 * 4), (2, 6 * 15),
    (1, 45 * 8), (1, 22 * 9), (2, 25 * 11), (2, 7 * 50),

    (2, divide(144, 9)), (1, divide(114, 6)), (0, divide(450, 15)),
    (1, divide(216, 12)), (0, divide(392, 7)), (2, divide(255, 17)),
    (1, divide(322, 14)), (0, divide(960, 8)), (1, divide(504, 18)),
    (1, divide(720, 24)), (0, divide(351, 13)), (2, divide(156, 12)),

    (2, 84 - 39 + 26), (3, 8 * 24 - 57), (1, divide(185 - 17, 7)),
    (1, 6 * 14 + 19), (3, 45 + 18 * 4), (1, 610 - (85 + 127)),
    (1, (37 + 23) * 6), (0, divide(78 + 66, 8)), (2, 5 * 18 - 7 * 11),
    (1, divide(252, 9) - 16), (0, 26 * 15 + 18 * 8), (2, (16 - 3) * 22),
)


class Transfer28Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).parent / "evals" / "transfer28.py"
        cls.rows = runpy.run_path(str(source))["cases"]()

    def test_identifiers_and_prompts(self):
        self.assertEqual(len(self.rows), 120)
        for key in ("id", "prompt"):
            self.assertEqual(len({row[key] for row in self.rows}), 120)
        self.assertEqual(len({row["pair"] for row in self.rows}), 60)
        for row in self.rows:
            self.assertEqual(set(row), {
                "id", "pair", "prompt", "expected", "task", "section", "suite", "form"
            })
            self.assertTrue(row["id"].startswith("transfer28"))
            self.assertIsInstance(row["pair"], str)
            self.assertRegex(row["expected"], r"^[1-9][0-9]*\Z")
            self.assertEqual((row["section"], row["suite"], row["form"]),
                             ("mixed", "instruction", "literal"))
            self.assertEqual(row["prompt"].count("?"), 1)
            instruction = row["prompt"].split("?")[1]
            self.assertIn("digits", instruction)
            self.assertRegex(instruction, r"only|just|alone|nothing else|without any other")

    def test_accounts_and_answers(self):
        self.assertEqual(len(_KEY), 60)
        accounts = set()
        for i, (position, answer) in enumerate(_KEY):
            read, compute = self.rows[2 * i:2 * i + 2]
            with self.subTest(pair=read["pair"]):
                self.assertEqual(read["pair"], compute["pair"])
                self.assertEqual((read["task"], compute["task"]), ("extraction", "calculation"))
                def account(row):
                    return row["prompt"].split("?")[0].rsplit(". ", 1)[0]
                story = account(read)
                self.assertEqual(story, account(compute))
                accounts.add(story)
                numbers = re.findall(r"[0-9]+", story)
                self.assertIn(len(numbers), (2, 3, 4))
                self.assertEqual(len(set(numbers)), len(numbers))
                for quantity in numbers:
                    self.assertRegex(quantity, r"^[1-9][0-9]*$")
                for row in (read, compute):
                    self.assertEqual(re.findall(r"[0-9]+", row["prompt"]), numbers)
                self.assertEqual(read["expected"], numbers[position])
                self.assertEqual(compute["expected"], str(answer))
                self.assertNotIn(compute["expected"], numbers)
        self.assertEqual(len(accounts), 60)


if __name__ == "__main__":
    unittest.main()
