"""Checks confined to the original prose training records."""

from collections import Counter, defaultdict
import re
import unittest

from model.nano27.prose import examples


class ProseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = examples()
        cls.groups = defaultdict(list)
        for row in cls.rows:
            cls.groups[row["family"]].append(row)

    def test_generation_is_repeatable_and_returns_fresh_records(self):
        copy = examples()
        self.assertEqual(self.rows, copy)
        copy[0]["questions"].clear()
        copy[0]["answers"].clear()
        copy[-1].clear()
        self.assertEqual(self.rows, examples())

    def test_plain_english_and_unique_spans(self):
        passages = set()
        for row in self.rows:
            with self.subTest(family=row["family"], passage=row["passage"]):
                self.assertEqual(set(row), {"family", "passage", "questions", "answers"})
                self.assertRegex(row["family"], r"^[a-z_]+$")
                p = row["passage"]
                self.assertNotIn(p, passages)
                passages.add(p)
                self.assertTrue(p.endswith("."))
                self.assertLessEqual(3, p.count("."))
                self.assertLessEqual(p.count("."), 5)
                self.assertTrue(all(s[0].isupper() for s in p[:-1].split(". ")))
                for field in ("questions", "answers"):
                    self.assertIsInstance(row[field], list)
                    self.assertEqual(len(row[field]), 2)
                    self.assertEqual(len(set(row[field])), 2)
                for s in [p, *row["questions"], *row["answers"]]:
                    self.assertIsInstance(s, str)
                    self.assertTrue(s)
                    self.assertEqual(" ".join(s.split()), s)
                    self.assertNotRegex(s, r"[\d{}\[\]\n]|\s[.,?!]|[.!?]{2}")
                    self.assertNotRegex(s, r"(?i)\b(\w+) \1\b")
                    # All current choices have regular initial vowel sounds.
                    self.assertNotRegex(s, r"(?i)\b(?:a [aeiou]|an [b-df-hj-np-tv-z])")
                for q, a in zip(row["questions"], row["answers"]):
                    self.assertRegex(q, r"^[A-Z][^?]*\?$")
                    self.assertLessEqual(len(p) + len(q), 540)
                    self.assertNotIn(a.casefold(), q.casefold())
                    if a == "unknown":
                        self.assertNotIn(a, p.casefold())
                    else:
                        self.assertEqual(p.casefold().count(a.casefold()), 1)
                        self.assertRegex(p, r"(?<!\w)" + re.escape(a) + r"(?!\w)")

    def test_counterfactuals_change_every_supported_answer(self):
        self.assertGreaterEqual(len(self.groups), 80)
        for family, group in self.groups.items():
            with self.subTest(family=family):
                has_gap = any("unknown" in r["answers"] for r in group)
                self.assertEqual(len(group), 12 if has_gap else 8)
                self.assertGreaterEqual(len({q for r in group for q in r["questions"]}), 4)
                for left, right in zip(group[::2], group[1::2]):
                    for before, after in zip(left["answers"], right["answers"]):
                        if before == "unknown":
                            self.assertEqual(after, "unknown")
                        else:
                            self.assertNotIn(after, ("unknown", before))
                    # In direct exchanges the surrounding text must stay fixed.
                    if set(left["answers"]) == set(right["answers"]):
                        a, b = left["answers"]
                        swapped = left["passage"].replace(a, "{}").replace(b, a).replace("{}", b)
                        self.assertEqual(right["passage"], swapped)
                        self.assertEqual(right["questions"], left["questions"])

    def test_unanswered_questions_have_an_explicit_gap(self):
        # Check the missing subject as well as the cue. A passage saying that
        # the hour is missing can still give us the day, for example.
        gaps = {
            "night_visitor": ("hour|exact time", "mystery|only guess"),
            "sealed_envelope": ("who|name", "nobody|no clue"),
            "washed_ashore": ("port", "no way|puzzle"),
            "station_piano": ("who|name", "no idea|anonymous"),
            "first_prize": ("points|score", "to themselves|no scores"),
            "hollow_tree": ("how many", "uncertain|never found out"),
            "archive_gap": ("why|caused", "mystery|no surviving explanation"),
            "mystery_signal": ("direction", "no way|impossible"),
            "dialect": ("when", "nobody|no date"),
            "cave_tracks": ("how old|how long ago", "could not judge|uncertain"),
            "jam_labels": ("date", "never recorded|missing"),
            "studio_booking": ("fee|cost", "under discussion|yet to be decided"),
            "tea_card": ("how long|minutes", "unreadable|torn away"),
            "class_trip": ("what time|when", "undecided|yet to decide"),
            "parcel_window": ("new address|after the move", "yet to be chosen|undecided"),
            "poster_credit": ("who|name", "no record|mystery"),
            "railway_repair": ("what date|when", "yet to set|no date"),
            "radio_repeat": ("time of day|what hour", "yet to settle|hour open"),
            "empty_plinth": ("where", "mystery|no surviving record"),
            "council_minutes": ("how many", "no count|left out the tally"),
        }
        seen = set()
        indices = Counter()
        for row in self.rows:
            if "unknown" in row["answers"]:
                family = row["family"]
                seen.add(family)
                index = row["answers"].index("unknown")
                indices[index] += 1
                topic, cue = gaps[family]
                self.assertRegex(row["questions"][index].lower(), topic)
                self.assertRegex(row["passage"].lower(), cue)
        self.assertEqual(seen, set(gaps))
        self.assertEqual(indices[0], indices[1])
        fraction = sum(indices.values()) / (2 * len(self.rows))
        self.assertTrue(0.10 <= fraction <= 0.15)

    def test_questions_cannot_be_answered_by_wording_alone(self):
        answers = defaultdict(set)
        starts = defaultdict(Counter)
        for row in self.rows:
            for q, a in zip(row["questions"], row["answers"]):
                answers[row["family"], q].add(a)
                starts[q.split()[0]][a == "unknown"] += 1
        for key, values in answers.items():
            # Even an exact question about a missing fact must have multiple
            # different supported answers elsewhere within the same family.
            self.assertGreaterEqual(len(values - {"unknown"}), 2, key)
        for word in ("When", "Why", "How"):
            missing, present = starts[word][True], starts[word][False]
            self.assertGreater(min(missing, present), 0)
            self.assertLessEqual(max(missing, present), 2 * min(missing, present))

    def test_route_bindings_survive_both_wordings_and_order_changes(self):
        for row in self.groups["harbor_ferry"]:
            p = row["passage"]
            for q, a in zip(row["questions"], row["answers"]):
                if q.startswith("Which"):
                    destination = re.search(r"(?:for|to) (.+?)(?: board)?\?$", q).group(1)
                    self.assertRegex(p, rf"{a} (?:if you are going to|serves) {destination}\.")
                else:
                    boat = q.split()[-1].rstrip("?") if "destination" in q else q.split()[3]
                    self.assertRegex(p, rf"({boat} sails to {a} |for {a} should take the {boat}\.)")

    def test_actual_and_rumored_causes_are_not_interchanged(self):
        for row in self.groups["factory_delay"]:
            for q, a in zip(row["questions"], row["answers"]):
                if "customers" in q or "rumor" in q:
                    self.assertRegex(row["passage"], rf"(?:involving|cabinets on) {a}\.")
                else:
                    self.assertRegex(row["passage"], rf"(?:unfinished cabinets on|real cause was) {a}\.")


if __name__ == "__main__":
    unittest.main()
