"""Read each generated question independently and recover its role plan."""

from collections import Counter, defaultdict
from datetime import datetime
from itertools import permutations
import re
import unittest

from tuning.roles_corpus import rows


class RoleCorpusTests(unittest.TestCase):
    def test_splits(self):
        with self.assertRaises(ValueError):
            rows("other")
        seen, templates = set(), set()
        for split, count in (("train", 512), ("valid", 16)):
            data = rows(split)
            self.assertEqual(data, rows(split))
            self.assertEqual(Counter(r["family"] for r in data),
                             {f"roles_{split}_{k}": count for k in ("clock", "parallel", "sort", "order")})
            self.assertEqual(Counter(r["answer"].split()[0] for r in data),
                             dict(clock=count, parallel=count, highest=count // 2, lowest=count // 2, order=count))
            patterns, subjects = set(), defaultdict(set)
            plans = set()
            for row in data:
                self.assertEqual(set(row), {"prompt", "answer", "family"})
                key = " ".join(re.findall(r"\w+", row["prompt"].casefold()))
                self.assertNotIn(key, seen)
                seen.add(key)
                patterns.add(re.sub(r"\b(?:\d+|[a-z])\b", "_", key))
                # Count different openings, ignoring variable input data and lengths.
                subjects[row["family"]].add(re.split(r"\d|[.:]", row["prompt"], 1)[0])
                plans.add(row["answer"])
            self.assertFalse(patterns & templates)
            templates.update(patterns)
            for contexts in subjects.values():
                self.assertGreaterEqual(len(contexts), 6 if split == "train" else 2)
            self.assertEqual({p for p in plans if p.startswith("clock")},
                             {"clock add", "clock subtract", "clock add add", "clock add subtract",
                              "clock subtract add", "clock subtract subtract"})
            for word in ("before", "after"):
                self.assertTrue(any(set(p.split()[1:]) == {word} for p in plans))
            self.assertTrue(any("before" in p and "after" in p for p in plans))

    def clock(self, prompt):
        start, = re.findall(r"\d\d:\d\d", prompt)
        datetime.strptime(start, "%H:%M")
        self.assertIn("only the new time as HH:MM", prompt)
        actions = prompt.split("Please ")[1].split(".")[0].split(", then ")
        self.assertIn(len(actions), (1, 2))
        numbers, roles = start.split(":"), ["clock"]
        for action in actions:
            value, = re.findall(r"(\d+) minutes?\b", action)
            numbers.append(value)
            later = re.search(r"delay|later|add|increase|postpone|hands forward", action)
            earlier = re.search(r"advance|earlier|subtract|bring kickoff forward|decrease|sooner|hands back", action)
            self.assertNotEqual(bool(later), bool(earlier))
            roles.append("add" if later else "subtract")
        self.assertEqual(numbers, re.findall(r"\d+", prompt))
        return " ".join(roles)

    def parallel(self, prompt):
        times = re.findall(r"(\d+) minutes?\b", prompt)
        self.assertIn(len(times), (4, 5))
        self.assertEqual(times, re.findall(r"\d+", prompt))
        self.assertRegex(prompt, r"together|simultaneous|parallel|concurrently|at once")
        self.assertRegex(prompt, r"last|once all|all heads|every track|all results|all finish|everyone returns|longest|all are done")
        self.assertIn("total elapsed time in minutes? Reply only with an integer", prompt)
        return "parallel"

    def sort(self, prompt):
        entries = prompt.split(": ")[1].split(".")[0].split(", ")
        self.assertIn(len(entries), (4, 5, 6))
        scores = {}
        for entry in entries:
            label, score = re.fullmatch(r"([A-Z])(?:=| [a-z]+ )(\d+)", entry).groups()
            self.assertNotIn(label, scores)
            scores[label] = score
        self.assertEqual(len(set(scores.values())), len(entries))
        self.assertEqual(list(scores.values()), re.findall(r"\d+", prompt))
        self.assertEqual(list(scores), re.findall(r"\b[A-Z]\b", prompt))
        direction = prompt.split("Rank the labels ")[1].split(".")[0]
        high = re.match(r"highest|in descending|longest|from largest|most|heaviest|from most|tallest|from best", direction)
        low = re.match(r"lowest|in ascending|shortest|from smallest|fewest|lightest|from fewest|least|from worst", direction)
        self.assertNotEqual(bool(high), bool(low))
        return "highest" if high else "lowest"

    def order(self, prompt):
        self.assertNotRegex(prompt, r"\d")
        clauses = prompt.split(". ")[1:-1]
        roles, edges, labels = ["order"], [], []
        for clause in clauses:
            left, verb, right = re.fullmatch(r"([A-Z]) ([a-z ]+) ([A-Z])", clause).groups()
            labels.extend((left, right))
            forward = re.search(r"left|beat|before|above|ahead|precede|earlier|predates|in front", verb)
            reverse = re.search(r"right|lost|after|below|behind|follow|later|postdates", verb)
            self.assertNotEqual(bool(forward), bool(reverse))
            roles.append("before" if forward else "after")
            edges.append((left, right) if forward else (right, left))
        self.assertEqual(labels, re.findall(r"\b[A-Z]\b", prompt))
        self.assertIn(len(set(labels)), (4, 5, 6))
        self.assertEqual(len(edges), len(set(labels)) - 1)
        solutions = [p for p in permutations(set(labels)) if all(p.index(a) < p.index(b) for a, b in edges)]
        self.assertEqual(len(solutions), 1)
        chain = solutions[0]
        self.assertCountEqual(edges, zip(chain, chain[1:]))
        return " ".join(roles)

    def test_every_target(self):
        for row in rows("train") + rows("valid"):
            task = row["family"].split("_")[-1]
            prompt = row["prompt"]
            with self.subTest(prompt=prompt):
                if task in ("order", "sort"):
                    self.assertIn("only the uppercase labels joined without spaces", prompt)
                for n in re.findall(r"\d+", re.sub(r"\d\d:\d\d", "", prompt)):
                    self.assertRegex(n, r"^[1-9][0-9]?$")
                self.assertEqual(row["answer"], getattr(self, task)(prompt))


if __name__ == "__main__":
    unittest.main()
