"""Review anchors for the independent English reading confirmation set."""

import re
import unittest

from evals.confirm26 import cases


# Independently transcribed evidence. Brackets delimit the requested span,
# including its capitalization, within the relevant part of the sentence.
_EVIDENCE = (
    ("your [gloves] on the piano", "the [brass] hook"),
    ("a [plum] filling", "Each paper bag holds [six]"),
    ("drew a [fox]", "walked right across its [tail]"),
    ("[Pavel] replaced a cracked dial", "going back to [Dover]"),
    ("spell the name [Livia]", None),
    ("duo from [Cork]", "guest on [clarinet]"),
    ("Kayaks may land at [Elm Point]", "Larger boats must use the landing at [Reed Bend]"),
    ("bundle marked [fragile]", "[Juno] found a small dent"),
    ("moved the [orchids] into shade", "frog inside the empty [watering can]"),
    (None, "hello to [Pepper], our new mascot"),
    ("teapot [Admiral]", "crossed the [Atlantic]"),
    ("[triangles] mark air vents", "circles mark [pools]"),
    ("tag says [Finch]", "a tin of [biscuits]"),
    ("revised budget with [Farah]", "new heading is [outreach]"),
    ("in exchange for a [birdhouse]", None),
    ("one lap left, [Hector] was still in front", "[Mina] slipped past on the final bend and won"),
    ("letter [Q] with a magnet", "trace the little kite in [violet]"),
    ("ferry to [Bari]", "a [sneeze] from the next bunk woke me"),
    ("clump of [reeds] hid the entrance", "bubbles moving [upstream]"),
    (None, "a [cushion] for the wooden benches"),
    ("portrait of a [badger]", "visitor from [Leeds]"),
    ("grated [pears]", "scatter [almonds] over the rest"),
    ("[Nisha] recorded each move", "recorded each move in [chalk]"),
    ("[Blue] thread binds the town ledgers", "oldest volume still smells of [cloves]"),
    (None, "along the towpath all the way to [Solva]"),
    ("moon was a [lampshade]", "ocean was a [bedsheet]"),
    ("change comet to [meteor]", "surname is [Dube]"),
    ("inn on [Crane Street]", "carved [owl] still hangs above the entrance"),
    ("Starting in [April]", "stay open late on [Thursdays]"),
    ("follow the [silver] footprints", None),
    ("brass [compass] sewn into the lining", "needle pointed [west]"),
    ("dunes pale as [flour]", "it ended at a [nutshell]"),
    ("pottery orders from [Spain]", "questions about freight to [Omar]"),
    ("set the background to [black]", "Save each scan as a [TIFF]"),
    (None, "need [four] chairs"),
    ("came with [dill] instead of parsley", "chef sent a complimentary [sorbet]"),
    ("spun the globe with his [left] hand", "finger landed on [Peru]"),
    ("packet of old [stamps]", "wrapped the book in [newspaper]"),
    ("stripe of [quartz]", "a [canvas] pouch"),
    ("bell fell silent on [Saturday]", None),
)

# Pin the whole context and question for the eight omissions. An added fact
# or a reworded question requires renewed human review of answerability.
_OMISSIONS = {
    "05-b": (
        "This little bowl came out of a well near Orvieto. Fine scratches on "
        "the base spell the name Livia.",
        "What color is the bowl?",
    ),
    "10-a": (
        "The club vote was a draw, so we settled the matter by tossing a coin. "
        "Say hello to Pepper, our new mascot!",
        "How many votes did each side get?",
    ),
    "15-b": (
        "Offering two folding chairs in exchange for a birdhouse. Pickup in "
        "Millbrook. Both hinges have just been oiled.",
        "What material are the chair seats made of?",
    ),
    "20-a": (
        "The outdoor cinema has moved to the courtyard of the old foundry. "
        "Bring a cushion for the wooden benches and a blanket in case it gets cold.",
        "How much does a ticket cost?",
    ),
    "25-a": (
        "I rode my bicycle along the towpath all the way to Solva, stopping "
        "just once to tighten the bell. My jacket was caked with mud by then.",
        "What brand was the bicycle?",
    ),
    "30-b": (
        "For the lantern walk, follow the silver footprints to the arch. "
        "Volunteers with spare batteries will be waiting there.",
        "What time does the walk start?",
    ),
    "35-a": (
        "The string quartet has agreed to play at our wedding. They need four "
        "chairs without arms and a dry spot under the awning.",
        "What is the date of the wedding?",
    ),
    "40-b": (
        "The village bell fell silent on Saturday. A swarm of bees had settled "
        "inside the tower, and a local beekeeper came to collect them.",
        "What was the beekeeper's name?",
    ),
}


class Confirm26Tests(unittest.TestCase):
    def test_order_schema_and_independence(self):
        rows = cases()
        self.assertIsInstance(rows, list)
        self.assertEqual(len(rows), 80)
        self.assertEqual(rows, cases())
        for index, row in enumerate(rows):
            pair = f"confirm26-{index // 2 + 1:02d}"
            self.assertEqual(set(row), {"id", "pair", "suite", "form", "prompt", "expected"})
            self.assertEqual(row["id"], f"{pair}-{'ab'[index % 2]}")
            self.assertEqual(row["pair"], pair)
            self.assertEqual(row["suite"], "instruction")
            self.assertEqual(row["form"], "literal")
            self.assertLessEqual(len(row["prompt"]), 360)
        rows[0]["expected"] = "changed"
        self.assertEqual(cases()[0]["expected"], "gloves")

    def test_shared_context_and_variety(self):
        rows = cases()
        passages, questions, directions, missing_directions = set(), set(), set(), set()
        for start in range(0, 80, 2):
            first, second = rows[start:start + 2]
            p, blank, q, d = first["prompt"].splitlines()
            p2, blank2, q2, d2 = second["prompt"].splitlines()
            self.assertEqual((p, "", d), (p2, blank2, d2))
            self.assertEqual(blank, "")
            self.assertEqual(re.findall(r"\bunknown\b", d), ["unknown"])
            self.assertRegex(d, r"\b[Ii]f\b")
            self.assertLess(len(d.split()), 12)
            self.assertEqual(q.count("?"), 1)
            self.assertEqual(q2.count("?"), 1)
            self.assertNotEqual(first["expected"], second["expected"])
            missing = [r for r in (first, second) if r["expected"] == "unknown"]
            self.assertEqual(len(missing), int((start // 2 + 1) % 5 == 0))
            if missing:
                missing_directions.add(d)
            passages.add(p)
            questions.update((q, q2))
            directions.add(d)
        self.assertEqual(len(passages), 40)
        self.assertEqual(len(questions), 80)
        self.assertEqual(len(directions), 8)
        self.assertEqual(missing_directions, directions)
        self.assertEqual(len({tuple(p.lower().split()[:3]) for p in passages}), 40)
        self.assertGreaterEqual(len(set(re.findall("[a-z]+", " ".join(passages).lower()))), 500)
        self.assertGreaterEqual(len(set(re.findall("[a-z]+", " ".join(questions).lower()))), 230)

    def test_supported_spans_and_reviewed_omissions(self):
        rows = cases()
        self.assertEqual(len(_EVIDENCE), 40)
        answers, omissions = set(), set()
        for index, row in enumerate(rows):
            with self.subTest(item=row["id"]):
                p, _, q, d = row["prompt"].splitlines()
                evidence = _EVIDENCE[index // 2][index % 2]
                if evidence is None:
                    key = row["id"].removeprefix("confirm26-")
                    self.assertEqual((p, q), _OMISSIONS[key])
                    self.assertEqual(row["expected"], "unknown")
                    self.assertNotIn("unknown", p.lower())
                    omissions.add(key)
                    continue
                before, answer, after = re.fullmatch(r"(.*?)\[(.+?)\](.*)", evidence).groups()
                self.assertEqual(row["expected"], answer)
                self.assertIn(before + answer + after, p)
                span = re.compile(r"\b" + re.escape(answer) + r"\b", re.IGNORECASE)
                self.assertEqual(span.findall(p), [answer])
                self.assertNotRegex(q + " " + d, span)
                answers.add(answer.casefold())
        self.assertEqual(len(answers), 72)
        self.assertEqual(omissions, set(_OMISSIONS))


if __name__ == "__main__":
    unittest.main()
