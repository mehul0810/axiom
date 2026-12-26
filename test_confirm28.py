"""Validate the rendered assessment independently of its answer strings."""

import re
import runpy
import unittest
from fractions import Fraction
from pathlib import Path


cases = runpy.run_path(str(Path(__file__).with_name("evals") / "confirm28.py"))["cases"]

# Each function receives the quantities in reading order, including distractors.
# Return the requested fact and the value implied by the second question.
_CHECKS = (
    lambda maple, pear, pots: (pear, maple + pear),
    lambda printed, people, posted: (printed, printed - posted),
    lambda shelves, atlases, dictionaries: (shelves, shelves * atlases),
    lambda beads, bracelets: (beads, beads / bracelets),
    lambda crates, peaches, bruised: (bruised, crates * peaches - bruised),
    lambda conductors, band, choir: (choir, band + choir),
    lambda route, covered, stops: (covered, route - covered),
    lambda muffins, trays, price: (price, muffins * trays),
    lambda teams, players, referees: (referees, players / teams),
    lambda original, added, rows: (added, (original + added) / rows),
    lambda blue, yellow: (blue, blue + yellow),
    lambda months, seal, penguin: (months, seal - penguin),
    lambda buttons, jackets, hats: (hats, buttons * jackets),
    lambda pages, evenings, minutes: (pages, pages / evenings),
    lambda cups, cracked, capacity: (cracked, (cups - cracked) / capacity),
    lambda red, blue: (blue, red + blue),
    lambda seats, occupied: (seats, seats - occupied),
    lambda minutes, days, piano: (days, minutes * days),
    lambda menus, total: (menus, total / menus),
    lambda counter, racks, mugs: (counter, counter + racks * mugs),
    lambda stars, dots, moons: (dots, stars + moons),
    lambda goal, points, assists: (goal, goal - points),
    lambda packets, price, seeds: (seeds, packets * seeds),
    lambda length, banners: (length, length / banners),
    lambda logs, nights, used: (used, logs - nights * used),
    lambda meadow, creek: (creek, meadow + creek),
    lambda spool, used, lamps: (used, spool - used),
    lambda windows, cars: (cars, windows * cars),
    lambda prints, albums, pages: (pages, prints / albums),
    lambda books, book_price, pens, pen_price: (pen_price, books * book_price + pens * pen_price),
    lambda mon, tue, wed: (tue, mon + tue + wed),
    lambda earned, traded: (traded, earned - traded),
    lambda rows, seats, admission: (rows, rows * seats),
    lambda bulbs, per_row: (bulbs, bulbs / per_row),
    lambda bottles, capacity, unloaded: (unloaded, bottles / capacity - unloaded),
    lambda pasta, bread, minutes: (pasta, pasta + bread),
    lambda target, current, donors: (donors, target - current),
    lambda cameras, photos, lakes: (photos, cameras * photos),
    lambda seated, per_table, standing: (per_table, seated / per_table),
    lambda morning, fewer: (morning, morning + (morning - fewer)),
)


class Confirm28Test(unittest.TestCase):
    def test_shape_and_order(self):
        rows = cases()
        self.assertIsInstance(rows, list)
        self.assertEqual(len(rows), 80)
        self.assertEqual(rows, cases())
        self.assertEqual(len({row["id"] for row in rows}), 80)
        self.assertEqual(len({row["prompt"] for row in rows}), 80)
        self.assertEqual(len({row["pair"] for row in rows}), 40)
        self.assertEqual(len({row["prompt"].splitlines()[0] for row in rows}), 40)
        for index, row in enumerate(rows):
            with self.subTest(index=index):
                self.assertEqual(set(row), {
                    "id", "pair", "section", "task", "suite", "form", "prompt", "expected",
                })
                self.assertTrue(all(isinstance(v, str) and v.strip() == v and v for v in row.values()))
                self.assertTrue(row["id"].startswith("confirm28-"))
                self.assertEqual(row["task"], ("extraction", "calculation")[index % 2])
                self.assertEqual((row["section"], row["suite"], row["form"]),
                                 ("mixed", "instruction", "literal"))
                self.assertRegex(row["expected"], r"^[1-9][0-9]*$")

    def test_rendered_pairs_and_exact_answers(self):
        rows = cases()
        self.assertEqual(len(_CHECKS), 40)
        for index, solve in enumerate(_CHECKS):
            fact, math = rows[2 * index:2 * index + 2]
            with self.subTest(pair=fact["pair"]):
                self.assertEqual(fact["pair"], math["pair"])
                passage, lookup, rule = fact["prompt"].splitlines()
                repeat, question, repeated_rule = math["prompt"].splitlines()
                self.assertEqual(passage, repeat)
                self.assertEqual(rule, repeated_rule)
                self.assertNotEqual(lookup, question)
                self.assertRegex(rule, r"\b(number|digits)\b")
                self.assertRegex(rule, r"\b(only|just|alone)\b")
                for item, ask in ((fact, lookup), (math, question)):
                    self.assertEqual(item["prompt"].count("?"), 1)
                    self.assertTrue(ask.endswith("?"))
                    self.assertNotRegex(ask + rule, r"\d")
                values = re.findall(r"\d+", passage)
                self.assertIn(len(values), (2, 3, 4))
                self.assertTrue(all(re.fullmatch(r"[1-9][0-9]*", s) for s in values))
                extracted, calculated = solve(*map(Fraction, values))
                self.assertEqual(calculated.denominator, 1)
                self.assertEqual(fact["expected"], str(extracted))
                self.assertEqual(math["expected"], str(calculated))
                self.assertIn(fact["expected"], values)
                self.assertNotIn(math["expected"], values)


if __name__ == "__main__":
    unittest.main()
