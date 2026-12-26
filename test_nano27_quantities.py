"""Check the authored story interpretations against every generated label."""

from collections import Counter
import random
import re
import unittest

from model.nano27.quantities import _STORIES, examples


# Independently read each telling in mention order. Letters here denote the
# entities in extraction-question order. Only the story determines which
# quantities participate in the calculation and which way a comparison runs.
_CASES = {
    "night_watch": ("ab", "ba", lambda west, east: west + east),
    "photo_archive": ("abc", "cba", lambda negatives, prints, boxes: negatives + prints),
    "rail_journey": ("acb", "bac", lambda first, last, stop: first + last),
    "river_profile": ("ab", "ba", lambda height, depth: depth + height),
    "book_returns": ("abc", "cba", lambda slot, desk, loans: slot + desk),
    "longer_trail": ("ab", "ba", lambda lower, extra: lower + extra),
    "bilingual_issue": ("abc", "cba", lambda tamil, english, photos: tamil + english),
    "before_shipping": ("ab", "ba", lambda dispatched, left: left + dispatched),
    "capacity": ("abc", "cba", lambda seats, booked, staff: seats - booked),
    "evaporation": ("ab", "ba", lambda start, end: start - end),
    "photo_finish": ("ab", "ba", lambda blue, red: blue - red),
    "telescope_log": ("acb", "bac", lambda total, spoiled, minutes: total - spoiled),
    "starting_line": ("ab", "ba", lambda total, last: total - last),
    "seed_trials": ("cab", "bac", lambda sun, shade, pots: sun - shade),
    "under_budget": ("acb", "bca", lambda budget, cost, signs: budget - cost),
    "drilling_depth": ("ab", "ba", lambda core, sand: core - sand),
    "tile_mural": ("ab", "ba", lambda width, height: height * width),
    "sound_check": ("abc", "cba", lambda bars, takes, mics: takes * bars),
    "loom": ("ab", "ba", lambda advance, cycles: advance * cycles),
    "postcard_order": ("abc", "cba", lambda size, packs, bookmarks: size * packs),
    "scale_map": ("ab", "ba", lambda scale, length: length * scale),
    "recipe_batches": ("abc", "cba", lambda cups, batches, bowls: batches * cups),
    "field_cameras": ("ab", "ba", lambda valley, ratio: ratio * valley),
    "menu_choices": ("abc", "cba", lambda fillings, breads, drinks: fillings * breads),
    "ferry_crossings": ("ab", "ba", lambda total, load: total / load),
    "even_shelves": ("abc", "cba", lambda journals, shelves, maps: journals / shelves),
    "ticking_clock": ("ab", "ba", lambda swings, minutes: swings / minutes),
    "film_roll": ("ab", "ba", lambda frames, speed: frames / speed),
    "ticket_revenue": ("abc", "cba", lambda receipts, paid, free: receipts / paid),
    "route_average": ("abc", "cba", lambda distance, days, photos: distance / days),
    "stretch_ratio": ("ab", "ba", lambda enlarged, original: enlarged / original),
    "cable_segments": ("abc", "cba", lambda reel, length, minutes: reel / length),
    "platform": ("abc", "bac", lambda aboard, joined, off: aboard - off + joined),
    "rolling_stock": ("abcd", "cdba", lambda start, sales, delivery, bells: start + delivery - sales),
    "soil_sample": ("abc", "cba", lambda sample, gravel, sand: sample - gravel - sand),
    "campaign": ("adbc", "dcba", lambda target, market, fair, helpers: target - market - fair),
    "edited_cut": ("abc", "cba", lambda original, removed, ending: original + ending - removed),
    "lapping_routes": ("abc", "cba", lambda green, gold, shared: green - shared + gold),
    "wetlands": ("abcd", "dcab", lambda reeds, water, wood, posts: wood + reeds + water),
    "recount": ("abc", "bac", lambda total, blank, unreadable: total - (blank + unreadable)),
    "shipping_crates": ("abc", "cba", lambda pears, crates, bruised: crates * pears - bruised),
    "choir": ("bacd", "dcab", lambda width, rows, solos, lights: solos + width * rows),
    "weekly_orders": ("abc", "cba", lambda apples, pears, weeks: weeks * apples + weeks * pears),
    "reserved_desks": ("abc", "cab", lambda desks, reserved, rooms: desks * rooms - reserved * rooms),
    "garden_border": ("abc", "cba", lambda length, width, path: length * width - path),
    "payroll": ("abc", "cba", lambda fee, cushions, bonus: bonus + cushions * fee),
    "costume_room": ("abcd", "dcab", lambda coats, cb, shirts, sb: shirts * sb + coats * cb),
    "match_scores": ("abcd", "cdba", lambda owls, op, foxes, fp: owls * op - foxes * fp),
    "pantry": ("abc", "cba", lambda school, market, homes: (school + market) / homes),
    "practice_sessions": ("abcd", "cdba", lambda fri, sat, sessions, band: (sat + fri) / sessions),
    "banner_ribbons": ("abc", "cba", lambda spool, spare, banners: (spool - spare) / banners),
    "copy_editing": ("bacd", "adcb", lambda pages, editor, helpers, art: (pages - editor) / helpers),
    "laboratory_racks": ("abc", "cab", lambda racks, vials, size: vials * racks / size),
    "class_supplies": ("abc", "cba", lambda supply, classes, old: old + supply / classes),
    "reading_club": ("abc", "cba", lambda books, groups, lent: (books - lent * groups) / groups),
    "bakery_display": ("abcd", "dcab", lambda trays, rolls, loose, stands: (loose + rolls * trays) / stands),
}


class QuantityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = examples()

    def test_reproducible_fresh_rows(self):
        state = random.getstate()
        other = examples()
        self.assertEqual(random.getstate(), state)
        self.assertEqual(other, self.rows)
        other[0]["facts"].clear()
        self.assertTrue(self.rows[0]["facts"])

    def test_coverage_and_unique_passages(self):
        self.assertEqual(len(_CASES), 56)
        self.assertEqual(Counter(r["family"] for r in self.rows), {k: 96 for k in _CASES})
        self.assertEqual(len(set(r["passage"] for r in self.rows)), len(self.rows))
        self.assertEqual({s.family for s in _STORIES}, _CASES.keys())
        for story in _STORIES:
            group = [r for r in self.rows if r["family"] == story.family]
            n = len(story.extract)
            self.assertEqual(Counter(r["index"] for r in group), {i: 96 // n for i in range(n)})
            self.assertEqual(Counter(r["extract"] for r in group), {q: 96 // n for q in story.extract})
            self.assertEqual(Counter(r["compute"] for r in group), {story.question: 48, story.alternate: 48})

    def _evaluate(self, expression, facts):
        stack = []
        for token in expression:
            if type(token) is int:
                self.assertIn(token, range(len(facts)))
                stack.append(facts[token])
                continue
            self.assertIn(token, {"+", "-", "*", "//"})
            self.assertGreaterEqual(len(stack), 2)
            y, x = stack.pop(), stack.pop()
            if token == "//":
                self.assertEqual(x % y, 0)
            result = {"+": x + y, "-": x - y, "*": x * y, "//": x // y}[token]
            self.assertGreater(result, 0)
            stack.append(result)
        self.assertEqual(len(stack), 1)
        return stack[0]

    def test_all_stories(self):
        stories = {s.family: s for s in _STORIES}
        for row in self.rows:
            text = row["passage"]
            with self.subTest(passage=text):
                self.assertEqual(set(row), {"family", "passage", "extract", "compute", "facts",
                                            "index", "expression", "explanation"})
                self.assertLessEqual(len(text), 360)
                self.assertTrue(text.endswith("."))
                for key in ("extract", "compute", "explanation"):
                    self.assertNotRegex(row[key], r"[0-9{}]")
                    self.assertTrue(row[key].endswith("." if key == "explanation" else "?"))
                facts = row["facts"]
                self.assertIn(len(facts), (2, 3, 4))
                self.assertTrue(all(type(f) is int and f > 0 for f in facts))
                self.assertEqual(len(set(facts)), len(facts))
                self.assertEqual(re.findall(r"\b[0-9]+\b", text), list(map(str, facts)))
                self.assertEqual(re.findall(r"[0-9]+", text), list(map(str, facts)))
                self.assertIs(type(row["index"]), int)
                self.assertIn(row["index"], range(len(facts)))

                story = stories[row["family"]]
                first, second, expected = _CASES[story.family]
                # The story audit specifies both mention orders independently
                # of the production template parser and postfix generator.
                matches = []
                for template, order in ((story.first, first), (story.second, second)):
                    values = dict(zip(order, facts))
                    if template.format(**values) == text:
                        matches.append(values)
                self.assertEqual(len(matches), 1)
                values = matches[0]
                roles = sorted(values)
                literal = roles[story.extract.index(row["extract"])]
                self.assertEqual(facts[row["index"]], values[literal])
                answer = self._evaluate(row["expression"], facts)
                self.assertEqual(answer, expected(*(values[k] for k in roles)))
                self.assertNotIn(answer, facts)
                self.assertLessEqual(answer, 144)
                self.assertEqual(row["explanation"], story.explanation)
                if story.family == "lapping_routes":
                    self.assertLess(values["c"], min(values["a"], values["b"]))
                if story.family == "platform":
                    self.assertLess(values["c"], values["a"])


if __name__ == "__main__":
    unittest.main()
