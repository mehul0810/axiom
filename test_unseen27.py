"""Offline checks for the sealed 2.7 reading sections. No model required."""

import re
import runpy
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path


# Load only the sealed file, independently of any evaluation package setup.
cases = runpy.run_path(str(Path(__file__).parent / "evals" / "unseen27.py"))["cases"]


# Each cue locates the requested number in its original context. Each function
# reads the quantities in passage order, including distractors, independently
# of both supplied labels. Fractions expose accidental inexact division.
_NUMERIC_ORACLE = (
    ("28 on Sunday", lambda sat, sun: sat + sun),
    ("19 of them had flown away", lambda start, left: start - left),
    ("7 identical bundles", lambda bundles, stems: bundles * stems),
    ("96 negatives", lambda negatives, sleeves, sheets: negatives / sleeves),
    ("9 boarded", lambda aboard, off, on: aboard - off + on),
    ("16 rolls apiece", lambda trays, size, gift, bags: trays * size + gift),
    ("18 for guests", lambda badges, guests, teams: (badges - guests) / teams),
    ("25 booklets", lambda cartons, size, smudged: cartons * size - smudged),
    ("150 meter path home", lambda laps, track, path, minutes: laps * track + path),
    ("33 from Pine Street", lambda elm, pine, crates: (elm + pine) / crates),
    ("124 seats", lambda first, second, capacity: first - second),
    ("20 bottles to the school", lambda coolers, size, school, cafes: (coolers * size - school) / cafes),
    ("5 equal pieces", lambda rope, dock, pieces, joined: (rope - dock) / pieces * joined),
    ("63.", lambda bare, leafy, autumn: bare + leafy - autumn),
    ("4 times daily", lambda blue, red, days: (blue + red) * days),
    ("48 bulbs", lambda wall, rows, gate: gate - wall / rows),
    ("24 blue ones", lambda white, blue, chips, shelves: (white + blue - chips) / shelves),
    ("50 dollars", lambda price, jars, loaf, paid: paid - (price * jars + loaf)),
    ("35 kilograms", lambda load, pallet: load - pallet),
    ("84 copies", lambda flyers, volunteers, used: flyers / volunteers - used),
    ("8 minutes", lambda first, rest, second: first + second),
    ("18.", lambda floats, stars, arch, stock: stock - floats * stars - arch),
    ("24 for an order", lambda fired, packed, sold: fired - packed - sold),
    ("7 from Ridge to Lake", lambda first, second: 2 * (first + second)),
    ("45 minutes", lambda rooms, monday: monday + 2 * monday),
    ("13 came in", lambda queue, new, rate, days: queue + new - rate * days),
    ("9 coasters", lambda tiles, coasters, gift: tiles / coasters * gift),
    ("28 moths", lambda old, ratio, minutes: old * ratio - old),
    ("48.", lambda stock, delivery, cupboards, used: (stock + delivery) / cupboards * used),
    ("37 pages", lambda goal, morning, afternoon, book: goal - morning - afternoon),
    ("18 liters", lambda old, multiple, poured: old * multiple - poured),
    ("12 rounds", lambda total, rounds, wins: total / rounds * wins),
    ("15 minutes", lambda studio, setup, packing, takes: (studio - setup - packing) / takes),
    ("7 yellow beads", lambda boxes, red, yellow, marbles: boxes * (red + yellow)),
    ("56 runners", lambda registered, absent, size: (registered - absent) / size),
    ("4 percussionists", lambda strings, wind, percussion: strings + wind + percussion),
    ("21 square meters", lambda width, height, mural: width * height - mural),
    ("11 labels on pickles", lambda size, sheets, pickles, cost: size * sheets + pickles),
    ("12 bins", lambda bins, packs, melted: bins * packs - melted),
    ("8 extra towels", lambda towels, floors, extra: towels / floors + extra),
    ("6 muffins in each box", lambda muffins, size, bought: muffins / size - bought),
    ("31 kilograms", lambda total, frame, crates: (total - frame) * crates),
    ("3 screws from every pile", lambda screws, piles, used: screws / piles - used),
    ("5 centimeters off", lambda pieces, length, trim: pieces * (length - trim)),
    ("8 were blank", lambda votes, blank: (votes - blank) / 2),
    ("14 wooden clocks", lambda window, fewer, wood: window - fewer + wood),
    ("85 dollars", lambda classes, each, donor, bus: classes * each + donor - bus),
    ("5 entire trays", lambda trays, punnets, used: (trays - used) * punnets),
    ("30 minutes elapsed", lambda express, local, visit: express + local + visit),
    ("90 per show", lambda shows, students, staff, hall: shows * (hall - students - staff)),
    ("7 sketches", lambda rows, photos, sketches, repairs: rows * photos + sketches - repairs),
    ("84 hardbacks", lambda hard, paper, boxes, opened: (hard + paper) / boxes * opened),
    ("2 hours", lambda booked, outage, rate: (booked - outage) * rate),
    ("65 tent pegs", lambda stock, per_tent, tents, gift: stock - per_tent * tents - gift),
    ("29 and lost none", lambda gained, lost, next_week, start: start + gained - lost + next_week),
    ("5 per child", lambda adult, child, adults, children: adult * adults + child * children),
    ("65 for a trellis", lambda wire, fence, trellis, reels: (wire - fence - trellis) / reels),
    ("14 kilometers", lambda pace, hours, rest, finish: pace * hours + finish),
    ("35 fish apiece", lambda small, each_s, large, each_l: small * each_s - large * each_l),
    ("24 proofs", lambda copies, proofs, pack, shop: (copies - proofs) / pack - shop),
)


# Mark answer boundaries inside short supporting quotations. For unknowns,
# pin the reviewed question so that a different query cannot inherit its key.
_SPAN_ORACLE = (
    ("at [Finch Square] instead", "desk stays at [Alder Gate]."),
    ("to [Ivo] just", "it [under his seat] and"),
    ("[Leena Moss] carved", "?In what year did the gallery acquire the bronze figures?"),
    ("the [lemon zest] after", "the [toasted almonds] on"),
    ("to [Glass Yard] in", "in [April]."),
    ("task to [Petra].", "[Oren] suggested"),
    ("a [curlew] near", "?What color was the observer's notebook?"),
    ("from [Reed Farm].", "a [fox]."),
    ("The [violas] now", "beside the [harp]."),
    ("film [Quiet Water] while", "in [Leeds],"),
    ("the [sewing room].", "a [supervisor]."),
    ("[Wren] carried", "[Sol] checked"),
    ("[Brass] telescope", "The [tripod] in"),
    ("?What is the publisher's name?", "by [Sue Lin]."),
    ("lies [Moss Island].", "must [dismount] before"),
    ("[Kite] made the first", "for [West Field] before"),
    ("stray [Fig] after", "?In which town did the children find the animal?"),
    ("In [Lime Ward] it", "at [dawn]."),
    ("served [plum jam] with", "with [orange curd] but"),
    ("class in [Bristol].", "it [Soft Clay]."),
    ("ending [predictable].", "the [lighting]."),
    ("a [signed declaration] to", "the [kiosk]."),
    ("?What species of bird formed the colony?", "on [Beacon Rock],"),
    ("Thanks, [Noel].", "on [Friday]."),
    ("[Eda Reed] plays", "a [ballad]."),
    ("Its [red] companion", "hidden [beneath the floorboards] when"),
    ("rented [bicycles] instead", "A [broken chain] forced"),
    ("and [mint] beside", "?How tall is the tunnel?"),
    ("prize to [Cedar].", "[Moss] won"),
    ("from [Glen School].", "on [Tuesday]."),
    ("?In what year did Pia win the competition?", "brother [Ellis] framed"),
    ("new [belt] silenced", "the [filter] finally"),
    ("gave [Cedar Hall] in", "of [Ash Lodge]."),
    ("up in [Quito].", "in [Cusco]."),
    ("from [Deer Camp].", "of [fallen branches],"),
    ("a [study].", "a [pantry]."),
    ("plays [jazz] before", "a [poetry reading] replaces"),
    ("[Lark] crossed", "[Swift] pulled even"),
    ("succeeded [Anil],", "?How many members voted in the election?"),
    ("the [shed],", "the [jetty]."),
)


class TestUnseen27(unittest.TestCase):
    def setUp(self):
        self.rows = cases()
        self.assertEqual(len(self.rows), 200)

    def test_contract_and_pairing(self):
        self.assertEqual(cases(), self.rows)
        self.assertEqual(len({row["id"] for row in self.rows}), 200)
        self.assertEqual(len({row["prompt"] for row in self.rows}), 200)
        self.assertEqual(len({row["pair"] for row in self.rows}), 100)
        self.assertEqual(Counter(row["task"] for row in self.rows),
                         {"extraction": 60, "calculation": 60, "language": 80})
        passages = set()
        phrases = {}
        for i in range(0, len(self.rows), 2):
            a, b = self.rows[i:i + 2]
            with self.subTest(pair=a["pair"]):
                self.assertEqual(a["pair"], b["pair"])
                self.assertNotEqual(a["expected"], b["expected"])
                passage = a["prompt"].splitlines()[0]
                self.assertNotIn(passage, passages)
                passages.add(passage)
                tasks = ("extraction", "calculation") if i < 120 else ("language", "language")
                for row, task in zip((a, b), tasks):
                    self.assertEqual(set(row), {
                        "id", "suite", "form", "section", "task", "pair", "prompt", "expected",
                    })
                    self.assertTrue(all(isinstance(v, str) and v.strip() == v and v for v in row.values()))
                    self.assertTrue(row["id"].startswith("u27-"))
                    self.assertEqual(row["suite"], "instruction")
                    self.assertEqual(row["form"], "literal")
                    self.assertEqual(row["section"], "mixed" if i < 120 else "language")
                    self.assertEqual(row["task"], task)
                    self.assertLessEqual(len(row["prompt"]), 410)
                    text, question = row["prompt"].splitlines()
                    self.assertEqual(text, passage)
                    self.assertRegex(question, r"[?.] .+\.$")
                    words = re.findall(r"\w+", row["prompt"].lower())
                    for j in range(len(words) - 11):
                        phrase = tuple(words[j:j + 12])
                        self.assertEqual(phrases.setdefault(phrase, row["pair"]), row["pair"])

    def test_stated_and_calculated_numbers(self):
        self.assertEqual(len(_NUMERIC_ORACLE), 60)
        for i, (cue, compute) in enumerate(_NUMERIC_ORACLE):
            stated, derived = self.rows[2 * i:2 * i + 2]
            with self.subTest(pair=stated["pair"]):
                text = stated["prompt"].splitlines()[0]
                self.assertEqual(text.count(cue), 1)
                self.assertEqual(stated["expected"], re.match(r"\d+", cue).group())
                numbers = re.findall(r"[0-9]+", text)
                result = compute(*map(Fraction, numbers))
                self.assertEqual(result.denominator, 1)
                self.assertEqual(derived["expected"], str(result))
                self.assertNotIn(derived["expected"], numbers)
                for row in (stated, derived):
                    self.assertRegex(row["expected"], r"^[0-9]+$")
                    self.assertIn("digits", row["prompt"].splitlines()[1])

    def test_verbatim_spans_and_absences(self):
        self.assertEqual(len(_SPAN_ORACLE), 40)
        rows = self.rows[120:]
        for block in range(0, len(rows), 10):
            self.assertEqual(sum(r["expected"] == "unknown" for r in rows[block:block + 10]), 1)
        for i, cues in enumerate(_SPAN_ORACLE):
            self.assertEqual(len(cues), 2)
            for row, cue in zip(rows[2 * i:2 * i + 2], cues):
                with self.subTest(case=row["id"]):
                    text, question = row["prompt"].splitlines()
                    self.assertIn("unknown", question)
                    self.assertNotIn("unknown", text.lower())
                    if cue.startswith("?"):
                        self.assertTrue(question.startswith(cue[1:] + " "))
                        self.assertEqual(row["expected"], "unknown")
                    else:
                        quote = cue.replace("[", "").replace("]", "")
                        self.assertEqual(text.count(quote), 1)
                        answer = re.search(r"\[([^]]+)\]", cue).group(1)
                        self.assertEqual(row["expected"], answer)
                        self.assertNotIn(answer.lower(), question.lower())


if __name__ == "__main__":
    unittest.main()
