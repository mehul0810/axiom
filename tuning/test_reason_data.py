"""Reconstruct answers from the rendered exercises without generator parameters."""

import re
import unittest
from datetime import datetime, timedelta
from itertools import permutations
from math import ceil

if __package__:
    from .reason_data import examples
else:
    from reason_data import examples


def solve(prompt):
    nums = [int(n) for n in re.findall(r"-?\d+", prompt)]
    words = prompt.split()
    if prompt.startswith("A studio"):
        need, have, per = nums
        return ceil((need - have) / per)
    if "hens" in prompt:
        animals, legs = nums
        hens, = (h for h in range(animals + 1) if h * 2 + (animals - h) * 4 == legs)
        return hens
    if prompt.startswith("A lamp"):
        price, rate, fee = nums
        return price - price * rate // 100 + fee
    if "mean of four" in prompt:
        mean, *scores = nums
        score, = (x for x in range(101) if (sum(scores) + x) / 4 == mean)
        return score
    if "beads" in prompt:
        count, r, b, broken = nums
        blue, = (n for n in range(count + 1) if n * r == (count - n) * b)
        return blue - broken
    if prompt.startswith("I add"):
        add, factor, sub, result = nums
        return (result + sub) // factor - add
    if prompt.startswith("A train"):
        hh, mm, trip, stop, _ = nums
        return (datetime(2000, 1, 1, hh, mm) + timedelta(minutes=trip + stop)).strftime("%H:%M")
    if prompt.startswith("Today"):
        days = "Sunday Monday Tuesday Wednesday Thursday Friday Saturday".split()
        return days[(days.index(words[2][:-1]) + nums[0] + 2) % 7]
    if "ski," in prompt:
        ski, skate, total = nums
        return (total - ski) + (total - skate)
    if "garden" in prompt:
        perimeter, diff = nums
        return next(w * (w + diff) for w in range(1, perimeter) if 2 * (2 * w + diff) == perimeter)
    if "finished before" in prompt:
        c, d, b, a, b_again = re.findall(r"\b[A-Z][a-z]+\b", prompt.split(". Of")[0])
        order, = (p for p in permutations((a, b, c, d))
                  if p.index(a) < p.index(b_again) and p.index(b) < p.index(c) < p.index(d))
        rank = re.search(r"who finished (\w+)\?", prompt)[1]
        return order["first second third last".split().index(rank)]
    if "different hat" in prompt:
        names = words[0][:-1], words[1], words[3]
        hats, = (p for p in permutations(("red", "blue", "green")) if p[1] == "blue" and p[0] != "red")
        return names[hats.index(re.search(r"Who wears (\w+)", prompt)[1])]
    if "boxes (" in prompt:
        letters = re.findall(r"\b[A-Z]\b", prompt.split(")")[0])
        claims = re.findall(r"It is (not )?in ([A-Z])", prompt)
        key, = (x for x in letters if sum((x == y) != bool(neg) for neg, y in claims) == 1)
        return key
    if "copper token" in prompt:
        square = "not square" not in prompt
        possible = [c for c in (True, False) if not c or square]
        return "yes" if all(c == ("non-copper" not in prompt) for c in possible) else "no"
    if prompt.startswith("Players"):
        order = re.search(r"order, (.+?)\.", prompt)[1].split(", ")
        start = re.search(r"(\w+) takes", prompt)[1]
        while order[0] != start:
            order.append(order.pop(0))
        return (order * nums[0])[nums[0] - 1]
    if prompt.startswith("Reverse"):
        return "".join(reversed(words[1][:-1 - nums[0]]))
    if "second largest" in prompt:
        nums.remove(max(nums))
        return max(nums) - min(nums)
    if "tap fills" in prompt:
        add, remove, water, mins = nums
        for _ in range(mins):
            water += add
            water -= remove
        return water
    if "Each jump" in prompt:
        return nums[-1] * 2 - nums[-2] + 1
    if "coupon" in prompt:
        _, total, step, first = nums
        return total - len(range(first, total + 1, step))
    if "wrong answer" in prompt:
        total, wrong, gain, penalty = nums
        return total * gain - wrong * (gain + penalty)
    if "swap seats" in prompt:
        seats = re.search(r"hold (.*?)\.", prompt)[1].split(", ")
        x, y = re.search(r"(\w+) and (\w+) swap", prompt).groups()
        updated = [{x: y, y: x}.get(z, z) for z in seats]
        target = re.search(r"left of (\w+)\?", prompt)[1]
        return updated[updated.index(target) - 1]
    raise AssertionError(prompt)


class TestReasonData(unittest.TestCase):
    def test_splits(self):
        train, valid = examples("train"), examples("valid")
        self.assertEqual((len(train), len(valid)), (160, 16))
        self.assertEqual(len({question for question, _ in train + valid}), 176)
        self.assertEqual(examples("train"), train)
        self.assertEqual(examples("valid"), valid)
        with self.assertRaises(ValueError):
            examples("test")

    def test_labels(self):
        for prompt, answer in examples("train") + examples("valid"):
            with self.subTest(question=prompt):
                self.assertIn("only", prompt)
                self.assertLess(len(prompt.split()), 55)
                self.assertEqual(answer, str(solve(prompt)))


if __name__ == "__main__":
    unittest.main()
