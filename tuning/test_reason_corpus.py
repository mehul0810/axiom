"""Recompute all answers from displayed text, independent of generator parameters."""

from collections import Counter, deque
from itertools import permutations, product
import re
import unittest

from tuning.reason_corpus import rows


def _allowed_orders(prompt):
    labels = re.search(r"[A-Z](?:, [A-Z])+", prompt)[0].split(", ")
    rules = re.findall(r"\b([A-Z]) (must precede|comes after|goes before) ([A-Z])\b", prompt)
    assert rules
    for order in permutations(labels):
        if all((order.index(x) > order.index(y)) == (rule == "comes after") for x, rule, y in rules):
            yield "".join(order)


def _finish_minute(durations):
    # Simulate all lanes one minute at a time, stopping at the common barrier.
    elapsed = 0
    while any(durations):
        durations = [max(0, remaining - 1) for remaining in durations]
        elapsed += 1
    return elapsed


def solve(prompt):
    values = [int(n) for n in re.findall(r"\d+", prompt)]
    if "printers takes" in prompt or "parallel builds" in prompt:
        first, *lanes, last = values
        return first + _finish_minute(lanes) + last
    if "test start late" in prompt or "crew's start" in prompt:
        target = values.pop(0 if "test start late" in prompt else -1)
        deadline = _finish_minute([target, *values])
        return max(delay for delay in range(deadline + 1) if target + delay <= deadline)
    if "No job can be split" in prompt:
        choices = product((False, True), repeat=len(values))
        return min(max(sum(v for v, side in zip(values, sides) if side == chosen)
                       for chosen in (False, True)) for sides in choices)
    if "linear orders" in prompt:
        return sum(1 for _ in _allowed_orders(prompt))
    if "from first to last" in prompt:
        answer, = _allowed_orders(prompt)
        return answer
    if "Which sign" in prompt:
        labels = re.search(r"[A-Z](?:, [A-Z])+", prompt)[0].split(", ")
        clues = re.findall(r"([A-Z]) is number (\d+) from the (left|right)", prompt)
        spaces = [None] * len(labels)
        for label, position, side in clues:
            index = int(position) - 1 if side == "left" else -int(position)
            assert spaces[index] is None
            spaces[index] = label
        available, = set(labels) - set(spaces)
        spaces[spaces.index(None)] = available
        return spaces[values[-1] - 1]
    if "Left queue" in prompt:
        queues = [deque(s.split(",")) for s in re.findall(r"front first: ([A-Z,]+)", prompt)]
        side = int("starting on the right" in prompt)
        result = []
        while any(queues):
            if queues[side]:
                result.append(queues[side].popleft())
            side = 1 - side
        return "".join(result)
    if "Points earned" in prompt:
        scores = dict(zip(re.findall(r"([A-Z])=", prompt), values))
        return "".join(sorted(sorted(scores), key=scores.get, reverse="highest" in prompt))
    if "cartons" in prompt:
        a, x, b, y = values
        return sum([x] * a + [y] * b)
    if "Seats run" in prompt:
        circle = deque(re.search(r"[A-Z](?:, [A-Z])+", prompt)[0].split(", "))
        start = re.search(r"From ([A-Z]),", prompt)[1]
        circle.rotate(-circle.index(start))
        circle.rotate(values[0] if "counterclockwise" in prompt else -values[0])
        return circle[0]
    raise AssertionError(prompt)


class CorpusTests(unittest.TestCase):
    def test_complete_balanced_disjoint_reproducible_corpus(self):
        families = set()
        seen = set()
        for split, count, size in (("train", 8, 256), ("valid", 2, 32)):
            data = rows(split)
            self.assertEqual(data, rows(split))
            counts = Counter(record["family"] for record in data)
            self.assertEqual(len(counts), count)
            self.assertEqual(set(counts.values()), {size})
            self.assertTrue(families.isdisjoint(counts))
            families.update(counts)
            for record in data:
                self.assertEqual(set(record), {"family", "prompt", "answer"})
                self.assertTrue(all(isinstance(v, str) and v.strip() == v and v for v in record.values()))
                question = re.split(r" (?:Reply|Return|Give|Concatenate) ", record["prompt"])[0].casefold()
                self.assertNotIn(question, seen)
                seen.add(question)

    def test_every_rendered_key(self):
        for split in ("train", "valid"):
            for record in rows(split):
                prompt = record["prompt"]
                self.assertEqual(str(solve(prompt)), record["answer"], prompt)

    def test_unknown_split(self):
        with self.assertRaises(ValueError):
            rows("test")
