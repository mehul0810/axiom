"""Check the rendered readings independently of their template fields and order."""

import unittest
from collections import Counter, defaultdict
from pathlib import Path
from runpy import run_path


# Only exercise the public, standalone generator. The two question fragments
# identify the outcome and its complement. Each clue picks the answer found in
# its corresponding context, where @ marks the full span (not a token index).
_RULES = {
    "river_bus": (
        "free", "pay",
        "under twelve only", "over only",
        "@ just turned eleven", "@ is thirteen",
    ),
    "dry_laundry": (
        "basket", "hanging",
        "still dry", "wet again",
        "@ hung under", "@ hung out",
    ),
    "bakery_clock": (
        "buy", "pass up",
        "at ten past", "at twenty-five",
        "@ rang at eight", "@ rang fifteen",
    ),
    "row_of_trees": (
        "before", "after",
        "started at the gate", "started at the pond",
        "@, a bench", "then the @.",
    ),
    "last_slice": (
        "more cake", "smaller share",
        "took the smaller", "took the larger",
        "@ held the knife", "@ got the plates",
    ),
    "mixed_drawers": (
        "box", "drawer",
        "drawer with the leaf", "drawer with the bird",
        "@ on the left", "@ on the right",
    ),
    "garden_shade": (
        "sunny", "shade",
        "two in the afternoon", "nine in the morning",
        "@ by the wall", "@ by the fence",
    ),
    "lost_boot": (
        "Whose boot", "other size",
        "was a six", "was an eight",
        "@ wore a size six", "@ wore a size eight",
    ),
    "market_change": (
        "home", "leave",
        "worth five", "worth ten",
        "ten cents for a bag of @", "twenty cents for a bag of @",
    ),
    "library_dates": (
        "with the star", "no star",
        "due next Monday", "due on Tuesday",
        "@ picked a book with a yellow", "@ picked one with a blue",
    ),
    "two_bridges": (
        "recommend", "closed",
        "replacing the ramp", "replacing the steps",
        "@ leads to a stone", "@ goes over a wooden",
    ),
    "pencil_marks": (
        "again", "left",
        "taller child", "shorter child",
        "upper line belonged to @", "lower one to @",
    ),
    "night_train": (
        "first", "last",
        "at the front car", "at the rear car",
        "carried @, mail", "mail and @,",
    ),
    "paper_kites": (
        "green", "blue",
        "seven points", "five points",
        "@ added three", "@ added two",
    ),
    "open_window": (
        "lost", "kept",
        "through the east", "through the west",
        "@ stood on the sill of the east", "@ stood at the west",
    ),
    "choir_pairs": (
        "joined", "waiting",
        "I sing the low", "I sing the high",
        "@ sings the high", "@ sings the low",
    ),
    "birthday_card": (
        "sister", "myself",
        "lives in the ocean", "lives on land",
        "from @ held a drawing of a whale", "from @ I found a drawing of a fox",
    ),
    "rain_gauge": (
        "cloud", "plain",
        "more rain", "less rain",
        "@ the water reached the fourth", "@ it barely reached the second",
    ),
    "torn_map": (
        "still see", "missing",
        "northern half", "southern half",
        "Above that fold had been the @", "below it the @",
    ),
    "snail_race": (
        "crossed", "late start",
        "pale shell was", "dark shell was",
        "a pale shell @", "a dark shell @",
    ),
    "school_lunch": (
        "right away", "wait",
        "to the first table", "to the second table",
        "@ was sixth", "@ was seventh",
    ),
    "nesting_bowls": (
        "give me", "brother",
        "largest", "smallest",
        "@ holds the middle", "@ fits inside",
    ),
    "workshop_noise": (
        "stopped", "kept",
        "one finger on the left", "two fingers on the left",
        "@ could see only my left", "@ could see only my right",
    ),
    "school_play": (
        "bright", "shadow",
        "wearing the tall", "wearing the crown",
        "crown had been on the head of @", "black hat had belonged to @",
    ),
    "fruit_ice": (
        "punch", "save",
        "all the moons", "all the stars",
        "@ came out as little moons", "@ came out as stars",
    ),
    "rare_stamp": (
        "trade", "once",
        "copy of the blue", "copy of the red",
        "blue one showing a @", "red one showing a @",
    ),
    "putting_up_tents": (
        "lend", "borrow",
        "keep their own", "swap their",
        "@ had six pegs", "@ had just two",
    ),
    "seed_packets": (
        "more", "fewer",
        "returned the tin", "returned one packet",
        "two packets of @", "one tin of @",
    ),
    "making_a_quilt": (
        "chin", "feet",
        "top edge under", "bottom edge under",
        "@ along the top", "@ along the bottom",
    ),
    "playground_whistle": (
        "guarding", "get in",
        "whistle twice", "whistle once",
        "@ started as guards", "@ started outside",
    ),
    "bakery_delivery": (
        "bicycle", "van",
        "ordered ten called", "ordered a dozen called",
        "@ ordered a dozen", "@ ordered ten",
    ),
    "river_stones": (
        "lose", "home",
        "let the smooth", "let the rough",
        "smooth @", "rough @",
    ),
    "evening_bus": (
        "park", "docks",
        "at six sharp", "at six thirty",
        "early one goes to @", "late one goes to @",
    ),
    "recipe_book": (
        "bowl", "add",
        "holding two cups", "holding four cups",
        "one cup of @", "two cups of @",
    ),
    "street_numbers": (
        "new", "open",
        "side with the trees", "side across from the trees",
        "fifteen is a @", "sixteen is a @",
    ),
    "picture_frames": (
        "new glass", "unbroken",
        "wider than", "taller than",
        "@ is twice as wide", "@ is twice as tall",
    ),
    "parking_sign": (
        "cost", "free",
        "twelve stayed longer", "one stayed longer",
        "@ arrived at noon", "@ arrived at one",
    ),
    "museum_tickets": (
        "visited", "still enter",
        "picture of a fish", "picture of a boat",
        "@ beside a fish", "@ beside a boat",
    ),
    "pool_lanes": (
        "door", "farther",
        "sign for lessons", "sign for laps",
        "@ is learning to float", "@ is halfway",
    ),
    "clothes_labels": (
        "wash", "pack",
        "to wash by hand", "to wash in the machine",
        "@ shows a hand", "@ shows a plain",
    ),
    "tide_chart": (
        "book", "skip",
        "sand is visible", "sand is under",
        "@ leaves at nine", "@ at three",
    ),
    "buying_ribbon": (
        "buy", "leave",
        "comes to eight", "comes to twelve",
        "@ costs two", "@ costs three",
    ),
    "town_clock": (
        "copy", "ignore",
        "time here in town", "time in the capital. Both",
        "@ reads five", "@ reads four",
    ),
    "recycling_day": (
        "truck", "waiting",
        "only the papers", "only the bottles",
        "@ has the slot", "@ has the round",
    ),
    "camp_calendar": (
        "circle", "rule out",
        "ends on Wednesday", "ends on Friday",
        "@ starts on Monday", "@ starts on Wednesday",
    ),
    "paint_mixing": (
        "poster", "set aside",
        "use the orange", "use the green",
        "red to the @", "blue to the @",
    ),
    "parade_flags": (
        "over", "before",
        "ninth flag", "tenth flag",
        "school is @", "next is @",
    ),
    "package_weight": (
        "weighed", "carried",
        "on the small", "on the floor",
        "@ weighs exactly", "@ weighs half",
    ),
    "birthday_secret": (
        "left", "right",
        "book on the left", "book on the right",
        "plans inside a @", "list inside a @",
    ),
    "hats_in_the_wind": (
        "dog", "hedge",
        "feather sticking", "cord sticking",
        "feather belonged to @", "cord belonged to @",
    ),
    "spare_key": (
        "key", "pass over",
        "lives above", "lives below",
        "@ lives on the top", "@ lives on the ground",
    ),
    "cracked_egg": (
        "cracked", "whole",
        "brown shell", "white shell",
        "@ I found a brown", "@ I found a white",
    ),
    "street_music": (
        "clearly", "silent",
        "the man stopped", "the woman stopped",
        "woman was playing the @", "a man was playing the @",
    ),
    "muddy_tracks": (
        "mop", "bucket",
        "mop to me", "mop to my brother",
        "@ was a row of stars", "Rings led from the @",
    ),
    "last_page": (
        "dog", "child",
        "from under the bed", "from the attic",
        "@ under the bed", "@ in the attic",
    ),
    "chess_match": (
        "won", "gave up",
        "black pieces gave up", "white pieces gave up",
        "white pieces was @", "@ with the black",
    ),
    "old_photo": (
        "followed", "home",
        "eyes closed", "eyes open",
        "@, was asleep", "@, was watching",
    ),
    "puppet_booth": (
        "sing", "out of sight",
        "raised my left", "raised my right",
        "left hand was a @", "right was a @",
    ),
    "sunken_treasure": (
        "find", "dig up",
        "dug at the cross", "dug at the circle",
        "cross marked the spot where we had hidden a @", "circle marked the hiding place of a @",
    ),
    "storm_lantern": (
        "lantern", "finished",
        "sums remained", "story remained",
        "@ was working on sums", "@ was writing a story",
    ),
    "repair_shop": (
        "tea", "wait",
        "plenty of springs", "plenty of straps",
        "@ needed a new spring", "@ needed a new strap",
    ),
    "beach_race": (
        "won", "later",
        "never caught up", "passed the leader",
        "@ took the lead", "@ a few steps behind",
    ),
    "missing_page": (
        "missing", "kept",
        "from eleven", "from twelve",
        "page twelve I had written a poem about a @", "page thirteen was a poem about a @",
    ),
    "picnic_baskets": (
        "first", "supper",
        "ate the hot", "ate the cold",
        "@ under the lid", "@ in the open basket",
    ),
}


class TestPassages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        module = Path(__file__).parent / "model" / "nano28" / "passages.py"
        cls.rows = run_path(str(module))["examples"]()

    def test_text_and_spans(self):
        self.assertEqual(len({r["passage"] for r in self.rows}), len(self.rows))
        self.assertEqual(Counter(r["family"] for r in self.rows), {key: 8 for key in _RULES})
        for r in self.rows:
            with self.subTest(family=r["family"], passage=r["passage"]):
                self.assertEqual(set(r), {"family", "passage", "questions", "answers"})
                text = r["passage"]
                self.assertTrue(50 <= len(text.split()) <= 100)
                self.assertNotRegex(text, r"[{}]|  |\s[.,?!]")
                self.assertEqual(text, text.strip())
                self.assertIn(text[-1], ".!")
                for values in (r["questions"], r["answers"]):
                    self.assertEqual(len(values), 2)
                    self.assertEqual(len(set(values)), 2)
                for question in r["questions"]:
                    self.assertTrue(question.endswith("?"))
                for answer in r["answers"]:
                    self.assertTrue(1 <= len(answer.split()) <= 3)
                    self.assertNotEqual(answer.lower(), "unknown")
                    self.assertEqual(text.count(answer), 1)
                    self.assertEqual(text.lower().count(answer.lower()), 1)
                    self.assertNotIn(answer.lower(), " ".join(r["questions"]).lower())

    def test_outcomes_follow_clues(self):
        for r in self.rows:
            with self.subTest(family=r["family"], passage=r["passage"]):
                q1, q2, yes, no, left, right = _RULES[r["family"]]
                text = r["passage"]
                self.assertNotEqual(yes in text, no in text)
                pairs = list(zip(r["questions"], r["answers"]))
                contexts = (left, right) if yes in text else (right, left)
                for marker, context in zip((q1, q2), contexts):
                    matches = [a for q, a in pairs if marker in q]
                    self.assertEqual(len(matches), 1)
                    self.assertIn(context.replace("@", matches[0]), text)

    def test_each_question_reverses_for_fixed_mentions(self):
        outcomes = defaultdict(Counter)
        roles = defaultdict(Counter)
        for r in self.rows:
            family = r["family"]
            mentions = tuple(sorted(r["answers"], key=r["passage"].index))
            for question, answer in zip(r["questions"], r["answers"]):
                outcomes[family, question, mentions][answer] += 1
                roles[family, question, answer][mentions.index(answer)] += 1
        self.assertEqual(len(outcomes), len(_RULES) * 8)
        self.assertEqual(len(roles), len(_RULES) * 8)
        for (_, _, mentions), results in outcomes.items():
            self.assertEqual(results, Counter(mentions))
        for results in roles.values():
            self.assertEqual(results, {0: 1, 1: 1})


if __name__ == "__main__":
    unittest.main()
