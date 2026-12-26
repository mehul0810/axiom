"""Label checks independent of the frozen records. Run with python3 -IB test_unseen28.py."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import runpy
import sys


SOURCE = Path(__file__).with_name("evals") / "unseen28.py"


def quotient(n, d):
    result, remainder = divmod(n, d)
    assert remainder == 0 and result > 0
    return result


# Each answer is derived independently from the passage numbers in reading order.
# The first expression selects the quantity requested by the literal question.
_NUMERIC_KEY = (
    lambda a, b: (b, a + b),
    lambda a, b: (a, a - b),
    lambda a, b, c: (b, a * b),
    lambda a, b: (b, quotient(b, a)),
    lambda a, b, c: (c, a - (b + c)),
    lambda a, b, c: (b, a + c),
    lambda a, b, c: (b, a * b + c),
    lambda a, b: (a, a - b),
    lambda a, b: (b, quotient(a, b)),
    lambda a, b: (b, a * b),

    lambda a, b, c: (b, quotient(b - a, c)),
    lambda a, b: (b, a + b),
    lambda a, b, c: (b, a - b),
    lambda a, b, c: (a, quotient(a, b)),
    lambda a, b, c: (c, a * b - c),
    lambda a, b: (a, a * b),
    lambda a, b, c: (b, a + b),
    lambda a, b, c: (b, a + b - c),
    lambda a, b: (a, b - a),
    lambda a, b: (a, quotient(b, a)),

    lambda a, b, c: (b, a * b),
    lambda a, b, c: (b, quotient(a + b, c)),
    lambda a, b: (a, a + b),
    lambda a, b, c: (b, a * b * c),
    lambda a, b, c: (b, a - b),
    lambda a, b: (b, quotient(a, b)),
    lambda a, b, c: (b, a * b - c),
    lambda a, b: (a, a * b),
    lambda a, b, c: (a, a + b),
    lambda a, b, c, d: (d, a - b * c - d),

    lambda a, b: (b, b - a),
    lambda a, b: (b, quotient(b, a)),
    lambda a, b, c, d: (d, a * c + b * d),
    lambda a, b, c: (a, a * c),
    lambda a, b, c: (b, a + b),
    lambda a, b, c: (b, a * b - c * b),
    lambda a, b: (a, a - b),
    lambda a, b, c: (a, quotient(b - a, c)),
    lambda a, b, c: (b, quotient(a, b)),
    lambda a, b, c, d: (c, d - (a * b + c)),

    lambda a, b: (b, a * b),
    lambda a, b, c: (b, a + c),
    lambda a, b, c: (c, c - a * b),
    lambda a, b: (a, b - a),
    lambda a, b: (a, quotient(a, b)),
    lambda a, b, c: (b, (a + b) * c),
    lambda a, b: (a, a * b),
    lambda a, b, c: (c, quotient(a, b) - c),
    lambda a, b, c: (b, a + b),
    lambda a, b, c: (a, a - b),

    lambda a, b, c: (a, quotient(a, b) + c),
    lambda a, b: (a, quotient(b, a)),
    lambda a, b, c, d: (c, quotient(a * b - c, d)),
    lambda a, b, c: (a, a * b),
    lambda a, b, c: (b, a - b + c),
    lambda a, b, c: (b, a - b),
    lambda a, b, c: (a, quotient(a + b, c)),
    lambda a, b: (b, a * b),
    lambda a, b, c: (b, quotient(a, b)),
    lambda a, b, c, d: (c, a * b - c - d),
)

# Independently locate quoted answers using zero-based word positions.
# None marks questions whose answer is absent from that passage.
_QUOTE_KEY = (
    (6, 14),
    ((1, 3), 15),
    ((13, 15), (6, 8)),
    (5, None),
    (9, 5),
    (9, 4),
    (4, 11),
    (5, None),
    (11, 14),
    (7, 13),
    (15, 5),
    ((13, 15), (6, 8)),
    (None, (5, 7)),
    (9, 4),
    (8, 14),
    (10, 3),
    (5, 9),
    (6, None),
    (14, 2),
    (13, 18),
)


def quote(words, position):
    if position is None:
        return "unknown"
    if isinstance(position, tuple):
        return " ".join(words[slice(*position)])
    return words[position]


def check(records, review=False):
    assert len(_NUMERIC_KEY) == 60 and len(_QUOTE_KEY) == 20
    assert len(records) == len({row["prompt"] for row in records}) == 160
    assert len({row["id"] for row in records}) == 160
    assert Counter(row["task"] for row in records) == {
        "extraction": 60, "calculation": 60, "language": 40,
    }
    assert sum(row["expected"] == "unknown" for row in records) == 4
    passages = set()
    for i in range(80):
        first, second = records[2 * i:2 * i + 2]
        section = "mixed" if i < 60 else "language"
        pair = f"unseen28-{section}-{i + 1 if i < 60 else i - 59:02d}"
        tasks = ("extraction", "calculation") if i < 60 else ("language", "language")
        left, right = first["prompt"].splitlines(), second["prompt"].splitlines()
        assert len(left) == len(right) == 3 and left[0] == right[0] and left[2] == right[2]
        passage = left[0]
        assert passage not in passages and left[1] != right[1]
        passages.add(passage)
        assert first["expected"] != second["expected"]
        for row, suffix, task in zip((first, second), "ab", tasks):
            assert row["pair"] == pair and row["id"] == f"{pair}-{suffix}"
            assert row["section"] == section and row["task"] == task
            assert row["suite"] == "instruction" and row["form"] == "literal"
            assert all(isinstance(v, str) and v.strip() == v and v for v in row.values())
            assert row["prompt"].count("?") == 1
            if review:
                print(row["id"], row["prompt"], "=>", row["expected"], sep="\n")
        given = first["expected"], second["expected"]
        if i < 60:
            numbers = [int(n) for n in re.findall(r"\b[0-9]+\b", passage)]
            assert len(set(numbers)) == len(numbers) and 2 <= len(numbers) <= 4
            assert all(0 < n < 100 for n in numbers)
            assert left[2] == "Answer with digits only."
            assert not any(re.search(r"\d", line) for line in (left[1], right[1]))
            assert all(re.fullmatch(r"[1-9][0-9]?", n) for n in given)
            expected = tuple(map(str, _NUMERIC_KEY[i](*numbers)))
            assert int(given[0]) in numbers and int(given[1]) not in numbers
        else:
            assert "exactly" in left[2] and "reply unknown" in left[2]
            words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", passage)
            expected = tuple(quote(words, index) for index in _QUOTE_KEY[i - 60])
            for answer, question in zip(given, (left[1], right[1])):
                pattern = rf"\b{re.escape(answer)}\b"
                assert len(re.findall(pattern, passage)) == int(answer != "unknown")
                assert not re.search(pattern, question, re.I)
        assert given == expected, (pair, given, expected)


def test_unseen28():
    factory = runpy.run_path(str(SOURCE))["cases"]
    records = factory()
    check(records, review="--review" in sys.argv)
    assert records == factory()
    records[0]["expected"] = ""
    assert factory()[0]["expected"]


if __name__ == "__main__":
    test_unseen28()
    print("160 cases, 80 pairs, 60 extraction, 60 calculation, 40 language, 4 unknown")
    for source in (SOURCE, Path(__file__)):
        print(source.name, sha256(source.read_bytes()).hexdigest())
