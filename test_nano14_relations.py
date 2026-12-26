"""CPU-only checks for paired relation training. Set AXIOM_RELATION_SCALE=1 for 320k prompts."""
from collections import Counter
from itertools import islice, permutations
import os
import random
import re
import unittest
from unittest.mock import patch

from model.nano12 import spans
from model.nano14 import relations


class RelationTests(unittest.TestCase):
    def test_repeatable_and_local(self):
        state = random.getstate()
        for kind in ("logic", "reading"):
            sample = list(islice(relations.records(156, kind), 100))
            self.assertEqual(sample, list(islice(relations.records(156, kind), 100)))
            self.assertNotEqual(sample, list(islice(relations.records(157, kind), 100)))
        self.assertEqual(random.getstate(), state)
        with self.assertRaises(ValueError):
            next(relations.records(156, "unknown"))

    def test_scale_and_counterfactuals(self):
        count = 80000 if os.environ.get("AXIOM_RELATION_SCALE") == "1" else 2000
        for kind in ("logic", "reading"):
            seen, changes, positions = set(), Counter(), Counter()
            for (p, a), (q, b) in islice(relations.records(1401, kind), count):
                self.assertNotEqual(a, b)
                self.assertNotEqual(p, q)
                questions, bodies = [], []
                for prompt, answer in ((p, a), (q, b)):
                    seen.add(" ".join(prompt.casefold().split()))
                    pieces = list(spans.WORD.finditer(prompt))
                    self.assertLessEqual(len(pieces), 256)
                    for value in (a, b):
                        left, right = spans.target(prompt, value, pieces)
                        self.assertLess(right - left, 16)
                        if value == answer:
                            positions[4 * left // len(pieces)] += 1
                    parts = re.split(r"(?<=[.?])\s+", prompt)
                    (question,) = [s for s in parts if s.endswith("?")]
                    questions.append(question)
                    bodies.append(prompt.replace(question, ""))
                same_question = questions[0] == questions[1]
                self.assertNotEqual(same_question, bodies[0] == bodies[1])
                changes[same_question] += 1
            self.assertGreater(len(seen), 1.99 * count)
            for fixed in (False, True):
                self.assertGreater(changes[fixed], count / 4)
            for quarter in range(4):
                self.assertGreater(positions[quarter], count / 10)

    def test_solver_uses_rendered_evidence(self):
        cases = [
            ("Ali is shorter than Rui. Ali is taller than Eva. Who is the tallest?", "Rui"),
            ("Who is the youngest? Eli is older than Sam. Kim is younger than Sam.", "Kim"),
            ("Where does the second fastest person live? Bea lives in Lima. Ada lives in New York. "
             "Cleo is slower than Ada. Cleo calls La Paz home. Bea is faster than Ada.", "New York"),
            ("Who is Nia's maternal grandfather? Eve's father is Dave. Lou is the mother of Nia. "
             "Eve is the mother of Ray. Tim is the father of Lou.", "Tim"),
            ("Team Elm includes Nia. All green badge holders meet in the lobby. Team Pine includes Rio. "
             "Team Pine members all wear green badges. Team Elm members all wear blue badges. "
             "All blue badge holders meet in the library. Where does Rio meet?", "the lobby"),
        ]
        for prompt, expected in cases:
            self.assertEqual(relations._solve(prompt, "logic"), expected)
        facts = ("The final schedule puts Bea at 11:30. At first, Lou was booked for 09:45. "
                 "Lou's appointment was moved to 13:30. The first schedule listed Bea at 15:00.")
        for query, expected in (("What was Bea's first time slot?", "15:00"),
                                ("What time is Bea's appointment now?", "11:30"),
                                ("What time is Lou's appointment now?", "13:30")):
            self.assertEqual(relations._solve(query + "\n" + facts, "reading"), expected)

    def test_readback_of_flights_without_generator_grammar(self):
        # Independently extract the arrival city, including cases with the destination first.
        seen = Counter()
        for pair in islice(relations.records(53, "reading"), 1200):
            for prompt, answer in pair:
                query = re.search(r"Where did (\w+) fly to\?", prompt)
                if not query:
                    continue
                who = query[1]
                matches = re.findall(
                    rf"(?:{who} landed in |{who} flew from [\w ]+ to )([\w ]+)\."
                    rf"|{who} arrived in ([\w ]+) on a flight", prompt)
                self.assertEqual(len(matches), 1)
                self.assertEqual("".join(matches[0]), answer)
                seen[bool(matches[0][0])] += 1
        for destination_last in (False, True):
            self.assertGreater(seen[destination_last], 10)

    def test_generated_transitive_order_by_exhaustive_search(self):
        ranks = {"tallest": "taller", "oldest": "older", "fastest": "faster", "heaviest": "heavier",
                 "shortest": "shorter", "youngest": "younger", "slowest": "slower", "lightest": "lighter"}
        checked = 0
        for pair in islice(relations.records(27, "logic"), 840):
            for prompt, answer in pair:
                query = re.search(r"(?:[Ww]ho|Which person) is the (\w+)\?", prompt)
                if not query or query[1] not in ranks:
                    continue
                edges = re.findall(r"(\w+) is (\w+) than (\w+)\.", prompt)
                people = {p for a, _, b in edges for p in (a, b)}
                possible = [order[0] for order in permutations(people)
                            if all((order.index(a) < order.index(b)) == (relation == ranks[query[1]])
                                   for a, relation, b in edges)]
                self.assertEqual(possible, [answer])
                checked += 1
        self.assertGreater(checked, 200)

    def test_invalid_or_inconclusive_evidence_fails_closed(self):
        for prompt in ("Ali is taller than Rui. Rui is taller than Ali. Who is the tallest?",
                       "Ali is faster than Rui. Eva is faster than Rui. Who is the fastest?",
                       "Who is the mother of Sue? Lou coaches Joe.",
                       "Ken coaches Sue. Sam coaches Sue. Who supervises Sue's coach?"):
            with self.assertRaises(ValueError):
                relations._solve(prompt, "logic")
        with patch.object(relations, "_solve", return_value="wrong"):
            with self.assertRaisesRegex(ValueError, "inconsistent answer"):
                next(relations.records(9, "reading"))
        with patch.object(relations, "_pair", return_value=None) as draw:
            with self.assertRaises(RuntimeError):
                next(relations.records(9, "logic"))
            self.assertEqual(draw.call_count, 32)


if __name__ == "__main__":
    unittest.main()
