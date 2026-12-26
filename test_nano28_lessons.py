"""Audit the rendered lessons using English clues and independent arithmetic.

The answer key works from the visible text. It doesn't read the generator's
roles, random seed, example order, target index or arithmetic program.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import re
import runpy
import unittest


examples = runpy.run_path(
    str(Path(__file__).with_name("model") / "nano28" / "lessons.py")
)["examples"]


# Clues for each role in statements and literal questions. The last clue in
# every tuple identifies the optional unrelated detail.
COMPARE = {
    "library_shelves": ("top", "bottom", "lamps"),
    "orchard_crates": ("wooden", "plastic", "ladders"),
    "station_racks": ("east", "west", "machines"),
    "market_baskets": ("wicker", "wire", "stalls"),
    "classroom_jars": ("tall", "short", "desks"),
    "gallery_walls": ("north", "south", "benches"),
    "costume_chests": ("blue", "black", "mirrors"),
    "mail_bins": ("priority", "regular", "counters"),
}
# Inflows and outflows are inferred from the verb, not stored as relative signs.
INVENTORY = {
    "bakery_sales": "ovens",
    "pool_rentals": "lockers",
    "nursery_sales": "greenhouses",
    "pantry_donations": "volunteers",
    "bistro_delivery": "tables",
    "tailor_delivery": "mats",
    "print_shop": "printers",
    "craft_shop": "worktables",
    "bookshop_flow": "stands",
    "cafe_flow": "stools",
    "warehouse_flow": "bays",
    "garden_flow": "carts",
}
PACKS = {
    "lunch_boxes": ("grapes", "boxes", "carts"),
    "paint_sets": ("tubes", "sets", "easels"),
    "bead_pouches": ("beads", "pouches", "vendors"),
    "hiking_kits": ("bars", "kits", "guides"),
    "cupcake_trays": ("cupcakes", "trays", "mixers"),
    "concert_packets": ("tickets", "packets", "entrances"),
    "seed_envelopes": ("seeds", "envelopes", "tractors"),
    "quiz_rounds": ("questions", "rounds", "teams"),
    "ball_tubs": ("balls", "tubs", "courts"),
    "supply_cases": ("bits", "cases", "benches"),
    "editing": ("pages", "hours", "desks"),
    "bicycle_repair": ("bikes", "days", "toolboxes"),
    "labeling": ("bottles", "minutes", "docks"),
    "sorting": ("parcels", "minutes", "trucks"),
    "sewing": ("aprons", "days", "mannequins"),
    "tree_planting": ("trees", "hours", "areas"),
}
SEPARATE = {
    "egg_cartons": ("basket", "eggs", "cartons", "barns"),
    "letter_bags": ("bin", "letters", "bags", "scales"),
    "toy_boxes": ("bucket", "blocks", "boxes", "puzzles"),
    "soda_crates": ("fridge", "cans", "crates", "tags"),
    "cookie_tins": ("jar", "cookies", "tins", "booths"),
    "screw_packs": ("drawer", "screws", "packs", "aisles"),
    "apple_baskets": ("bag", "apples", "baskets", "wagons"),
    "eraser_cases": ("drawer", "erasers", "cases", "classrooms"),
    "flower_vases": ("jug", "roses", "vases", "shelves"),
    "stamp_albums": ("envelope", "stamps", "albums", "guides"),
    "candy_jars": ("bowl", "mints", "jars", "scoops"),
    "muffin_boxes": ("basket", "muffins", "boxes", "ovens"),
}
TWO_TYPES = {
    "flower_bundles": ("red", "yellow", "bouquets", "stalls"),
    "marker_sets": ("thin", "thick", "sets", "stools"),
    "fruit_bags": ("green", "red", "bags", "ladders"),
    "game_pouches": ("gold", "silver", "pouches", "tables"),
    "repair_kits": ("long", "short", "kits", "workbenches"),
    "tea_boxes": ("herbal", "black", "boxes", "kettles"),
    "lunch_trays": ("wheat", "rye", "trays", "sinks"),
    "marble_bags": ("blue", "white", "bags", "windows"),
    "button_tins": ("round", "square", "tins", "machines"),
    "plant_trays": ("tomato", "pepper", "trays", "fans"),
    "sticker_packs": ("glossy", "matte", "packs", "printers"),
    "pen_cups": ("black", "blue", "cups", "rooms"),
}
TRIAL = {
    "scan_trial": ("pages", "minutes", "cabinets"),
    "packing_trial": ("crates", "hours", "forklifts"),
    "weaving_trial": ("meters", "hours", "looms"),
    "canning_trial": ("cans", "seconds", "conveyors"),
}


def _role(family, text):
    words = set(re.findall("[a-z]+", text.lower()))
    if family in INVENTORY:
        if INVENTORY[family] in words:
            return "extra"
        # Exclude a business name and the stock phrase "on hand" before
        # checking action verbs such as "print" and "hand out".
        actions = set(text.lower().replace("print shop", "").replace("on hand", "").split())
        if actions & {"receive", "received", "print", "printed", "make", "made", "prepare", "prepared"}:
            return "in"
        if actions & {"sell", "sold", "rent", "rented", "give", "gave", "ship", "shipped", "hand", "handed"}:
            return "out"
        for time in ("opening", "closing"):
            if time in words:
                return time
    if family in TRIAL:
        quantity, time, other = TRIAL[family]
        if other in words:
            return "extra"
        prefix = "next" if "next" in words else "sample"
        if quantity in words:
            return prefix + "_count"
        if time in words:
            return prefix + "_time"
    for mapping in (COMPARE, PACKS, SEPARATE, TWO_TYPES):
        if family in mapping:
            keys = mapping[family]
            for index, name in enumerate(keys):
                if name in words:
                    return index if index < len(keys) - 1 else "extra"
    raise AssertionError((family, text))


def _shared(statement):
    return any(s in statement for s in ("evenly", "equal numbers", "steady rate", "constant pace"))


def _solve(family, sentences, values, question):
    if family in INVENTORY:
        if family == "pool_rentals" and "no returns" not in sentences["out"]:
            raise AssertionError("unknown number of towels returned")
        flow = values.get("in", 0) - values.get("out", 0)
        if "opening" in question and "closing" in values:
            return values["closing"] - flow
        if "closing" in question and "opening" in values:
            return values["opening"] + flow
        raise AssertionError("missing end of day")
    if family in TRIAL:
        rate, remainder = divmod(values["sample_count"], values["sample_time"])
        if remainder:
            raise AssertionError("non-integral rate")
        quantity, time, _ = TRIAL[family]
        if time in question and "next_count" in values:
            return Fraction(values["next_count"], rate)
        if quantity in question and "next_time" in values:
            return values["next_time"] * rate
        raise AssertionError("unknown target")
    if family in PACKS:
        split = _shared(sentences[0])
        if split != bool(re.search(r"\b(each|single|per)\b", question)):
            raise AssertionError("question repeats a given quantity")
        return Fraction(values[0], values[1]) if split else values[0] * values[1]

    if any(cue in question for cue in ("more", "exceed", "difference", "outnumber")):
        sign = -1
    elif any(cue in question for cue in ("total", "combined", "both kinds")):
        sign = 1
    else:
        raise AssertionError("no contrast in question")
    if family in COMPARE:
        return values[0] + sign * values[1]
    if family in SEPARATE:
        if _shared(sentences[1]) != ("single" in question):
            raise AssertionError("wrong scope")
        primary = Fraction(values[1], values[2]) if "single" in question else values[1] * values[2]
        return primary + sign * values[0]
    if family in TWO_TYPES:
        split = "each" in question
        if not all(_shared(sentences[i]) == split for i in (0, 1)):
            raise AssertionError("inconsistent groups")
        # Scale each type separately, then combine. The lesson does this in reverse.
        scale = Fraction(1, values[2]) if split else values[2]
        return values[0] * scale + sign * values[1] * scale
    raise AssertionError(family)


class LessonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = examples()

    def test_fresh_deterministic_rows(self):
        second = examples()
        self.assertEqual(self.rows, second)
        self.assertIsNot(self.rows, second)
        for a, b in zip(self.rows, second):
            self.assertIsNot(a, b)
            for field in ("facts", "expression"):
                self.assertIsNot(a[field], b[field])

    def test_distribution(self):
        families = COMPARE.keys() | INVENTORY.keys() | PACKS.keys() | SEPARATE.keys() | TWO_TYPES.keys() | TRIAL.keys()
        self.assertEqual(len(families), 64)
        self.assertEqual(Counter(r["family"] for r in self.rows), {name: 64 for name in families})
        self.assertEqual(len({r["passage"] for r in self.rows}), len(self.rows))
        self.assertEqual(Counter(len(r["facts"]) for r in self.rows), {2: 1024, 3: 2048, 4: 1024})
        self.assertEqual(Counter(len(r["expression"]) for r in self.rows), {3: 2048, 5: 2048})
        operators = Counter(t for r in self.rows for t in r["expression"] if isinstance(t, str))
        self.assertEqual(operators, {op: 1536 for op in ("+", "-", "*", "//")})
        positions = defaultdict(Counter)
        for row in self.rows:
            positions[len(row["facts"])][row["index"]] += 1
        for width, hits in positions.items():
            self.assertEqual(set(hits), set(range(width)))
            self.assertLess(max(hits.values()), 1.2 * min(hits.values()))

    def test_contrasts(self):
        for left, right in zip(self.rows[::2], self.rows[1::2]):
            family = left["family"]
            self.assertEqual(family, right["family"])
            self.assertEqual(left["index"], right["index"])
            self.assertNotEqual(left["compute"], right["compute"])
            self.assertNotEqual(left["expression"], right["expression"])
            changed = sum(a != b for a, b in zip(left["facts"], right["facts"]))
            self.assertEqual(changed, int(family in PACKS or family in TRIAL))
            before = left["passage"].split(". ")
            after = right["passage"].split(". ")
            self.assertEqual(sum(a != b for a, b in zip(before, after)), 1)

    def test_every_answer(self):
        for row in self.rows:
            with self.subTest(family=row["family"], passage=row["passage"]):
                self._audit(row)

    def _audit(self, row):
        self.assertEqual(set(row), {"family", "passage", "facts", "extract", "index", "compute", "expression"})
        family, passage, facts = row["family"], row["passage"], row["facts"]
        for field in ("extract", "compute"):
            self.assertRegex(row[field], r"^[A-Z][a-zA-Z ',]*\?$")
        self.assertNotEqual(row["extract"], row["compute"])
        self.assertRegex(passage, r"^[A-Z0-9][a-zA-Z0-9 '.,]*\.$")
        self.assertTrue(2 <= len(facts) <= 4)
        self.assertTrue(all(type(n) is int and n > 1 for n in facts))
        self.assertEqual(len(facts), len(set(facts)))
        self.assertEqual(facts, [int(n) for n in re.findall(r"\b\d+\b", passage)])
        sentences, values, positions = {}, {}, {}
        for index, text in enumerate(passage[:-1].split(". ")):
            role = _role(family, text)
            self.assertNotIn(role, values)
            positions[role] = index
            sentences[role] = text.lower()
            number, = re.findall(r"\d+", text)
            values[role] = int(number)
        self.assertEqual(len(values), len(facts))
        self.assertIs(type(row["index"]), int)
        self.assertEqual(row["index"], positions[_role(family, row["extract"])])
        expected = _solve(family, sentences, values, row["compute"].lower())
        self.assertEqual(expected, round(expected))
        self.assertGreater(expected, 0)
        self.assertNotIn(round(expected), facts)
        operands, stack = [], []
        for token in row["expression"]:
            if type(token) is int:
                self.assertIn(token, range(len(facts)))
                operands.append(token)
                stack.append(facts[token])
                continue
            self.assertGreaterEqual(len(stack), 2)
            right = stack.pop()
            left = stack.pop()
            if token == "//":
                result, remainder = divmod(left, right)
                self.assertEqual(remainder, 0)
            elif token == "*":
                result = left * right
            elif token == "+":
                result = left + right
            elif token == "-":
                result = left - right
            else:
                self.fail(f"bad operation {token}")
            self.assertGreaterEqual(result, 0)
            stack.append(result)
        self.assertCountEqual(operands, [v for k, v in positions.items() if k != "extra"])
        self.assertEqual(stack, [round(expected)])


if __name__ == "__main__":
    unittest.main()
