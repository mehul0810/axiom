"""Recompute answers using only the text given to the evaluated model."""
import re
import unittest
from collections import Counter
from datetime import datetime, timedelta

from tuning.reason_holdout import rows


def numbers(text):
    return list(map(int, re.findall(r"\d+", text)))


def clock_deadlines(text):
    h, m, *data = numbers(text.split(" Times can")[0])
    if "courier" in text:
        frequency, travel, h, m = [h, m] + data
        departure = datetime(2000, 1, 2, h, m) - timedelta(minutes=travel)
        while departure.minute % frequency:
            departure -= timedelta(minutes=1)
        return departure.strftime("%H:%M")
    base = datetime(2000, 1, 2, h, m)
    if "Boarding" in text:
        offset = -data[0]
    elif "Review" in text:
        offset = sum(data)
    else:
        offset = data[0] - sum(data[1:])
    return (base + timedelta(minutes=offset)).strftime("%H:%M")


def filtered_sort(text):
    limit = numbers(text.split("Keep costs")[1])[0]
    records = {}
    for letter, score, cost in re.findall(r"([A-Z])/(\d+)/(\d+)", text):
        if int(cost) == limit or (int(cost) > limit) == ("at least" in text):
            records[letter] = (int(score), int(cost))
    order = sorted(sorted(records), key=lambda x: records[x][0], reverse="highest" in text)
    if "last?" in text:
        return order[-1]
    if "rank of" in text:
        return 1 + order.index(text.split("rank of ")[1][0])
    n = numbers(text.split("A to Z. ")[1])[0]
    if "sum of costs" in text:
        return sum(records[x][1] for x in order[:n])
    return order[n-1]


def release_precedence(text):
    jobs = re.findall(r"([A-E])\((\d+),(\d+),([A-E+\-]+)\)", text)
    target = text.split("When does ")[1][0]
    started, done = {}, set()
    for minute in range(100):
        done.update(x for x, end in started.items() if end == minute)
        if target in done:
            return minute
        for x, release, length, deps in jobs:
            if x in started or minute < int(release):
                continue
            if set(re.findall("[A-E]", deps)) <= done:
                started[x] = minute + int(length)
                if x == target and "start?" in text:
                    return minute
    raise AssertionError("No completion")


def queue_reinsertion(text):
    first, *actions = text.split(". ")
    sequence = first.split(": ")[1].replace(" ", "")
    for action in actions:
        letter = action[0]
        if "cancels" in action:
            assert letter in sequence
            sequence = sequence.replace(letter, "")
        elif action.startswith("Serve"):
            sequence = sequence[1:]
        elif "rejoins" in action:
            assert letter not in sequence
            anchor = action[-1]
            if "back" in action:
                sequence += letter
            else:
                pair = letter + anchor if "before" in action else anchor + letter
                sequence = sequence.replace(anchor, pair)
        elif "Who is" in action:
            return sequence[numbers(action)[0]-1]
        elif "ahead of" in action:
            return sequence.index(action.split("ahead of ")[1][0])
    raise AssertionError("Missing question")


def mandatory_breaks(text):
    printers, duration, rest, period, _, goal = numbers(text)
    minute = items = 0
    while True:
        if items and items % period == 0:
            minute += rest
        minute += duration
        if "inclusive" in text and minute > goal:
            return items * printers
        items += 1
        if "inclusive" not in text and items * printers >= goal:
            return minute


class HoldoutTest(unittest.TestCase):
    def test_format_and_keys(self):
        data = rows()
        solvers = {f.__name__: f for f in (clock_deadlines, filtered_sort, release_precedence,
                                           queue_reinsertion, mandatory_breaks)}
        self.assertTrue(data == rows())
        self.assertEqual(Counter(x["family"] for x in data), dict.fromkeys(solvers, 40))
        self.assertEqual(len(set(x["prompt"] for x in data)), 200)
        for i, item in enumerate(data):
            with self.subTest(index=i):
                self.assertEqual(set(item), {"family", "prompt", "answer"})
                self.assertTrue(all(isinstance(v, str) and v.strip() for v in item.values()))
                self.assertEqual(item["answer"], str(solvers[item["family"]](item["prompt"])))


if __name__ == "__main__":
    unittest.main()
