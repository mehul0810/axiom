"""Compositional lessons. Only verify() executes the locally authored Python references."""
from random import Random
import re

from model.nano.tokenizer import Tokenizer
from model.nano11.sources import normal


# Prompt, code fragment and independently expressed small-input oracle.
_FILTERS = (
    ("positive", "x > 0", lambda x: x >= 1),
    ("negative", "x < 0", lambda x: x <= -1),
    ("even", "x % 2 == 0", lambda x: not (x & 1)),
    ("odd", "x % 2 != 0", lambda x: x & 1),
    ("nonzero", "x != 0", bool),
    ("divisible by three", "x % 3 == 0", lambda x: 3 * (x // 3) == x),
    ("greater than four", "x > 4", lambda x: x >= 5),
    ("less than minus two", "x < -2", lambda x: x <= -3),
)
_MAPS = (
    ("add one", "x + 1", lambda x: x - (-1)),
    ("subtract two", "x - 2", lambda x: x + (-2)),
    ("double it", "2 * x", lambda x: x + x),
    ("triple it", "3 * x", lambda x: sum([x]*3)),
    ("square it", "x ** 2", lambda x: x*x),
    ("negate it", "-x", lambda x: 0-x),
    ("cube it", "x ** 3", lambda x: x*x*x),
    ("take its remainder modulo five", "x % 5", lambda x: x-5*(x//5)),
    ("subtract it from ten", "10 - x", lambda x: 10+(-x)),
)
_OUTPUTS = (
    ("the resulting list in input order", "[{}]", list),
    ("the resulting list in reversed input order", "[{}][::-1]", lambda xs: list(reversed(xs))),
    ("the resulting list sorted in ascending order", "sorted({})", sorted),
    ("the sum, or zero if empty", "sum({})", sum),
)
_INPUTS = (
    (), (0,), (1, -1), (-3, -2, -1, 0, 1, 2, 3, 4, 5),
    (6, 3, 6, 9, 0, 7), (-4, -5, -3, -4, -6), (4, 5, 4, -2, -3, -2),
    (10, -15, 3, 1, 11, -20), (7, 7, 7), (17, 6, -8, 3, -9, 2, -7, 12, 0),
)


def _programs(test):
    # Withhold a whole filter/map pairing across all four outputs.
    for i, (keep, condition, accepts) in enumerate(_FILTERS):
        for j, (action, expression, apply) in enumerate(_MAPS):
            if (i == j) != test or (test and i >= 6):
                continue
            for output, pattern, aggregate in _OUTPUTS:
                if test:
                    prompt = (f"Implement process(values) in Python. From this integer list retain entries "
                              f"that are {keep}. For each, {action}. Give back {output}. Code only.")
                else:
                    prompt = (f"Write Python process(values). Keep only integers that are {keep}. "
                              f"For each retained element, {action}. Return {output}. Only code.")
                body = pattern.format(f"{expression} for x in values if {condition}")
                if test:
                    body = re.sub(r"\bx\b", "item", body)
                source = f"def process(values):\n    return {body}"
                cases = []
                for values in _INPUTS:
                    result = aggregate([apply(x) for x in values if accepts(x)])
                    cases.append(([list(values)], result))
                yield prompt, source, cases


# Written operation, executable specification, and its affine coefficients.
_RULES = (
    ("double the value", lambda n: 2*n, 2, 0),
    ("add three", lambda n: n+3, 1, 3),
    ("subtract the value from twenty", lambda n: 20-n, -1, 20),
    ("triple the value and subtract one", lambda n: 3*n-1, 3, -1),
)
_ROADS = ("blue", "red", "green", "gold")


def _orders(test):
    for first in range(4):
        for step in ((3,) if test else (1, 2)):
            yield first, (first+step) % 4


def _numbers(test):
    for first, second in _orders(test):
        start, f, a, b = _RULES[first]
        finish, g, c, d = _RULES[second]
        # Exclude examples where skipping or reversing operations looks right.
        remaining = 3 if test else 16
        for n in (range(42, 56) if test else range(1, 34)):
            result = g(f(n))
            if result != (a*c)*n + b*c + d:
                raise ValueError("Arithmetic oracle disagrees")
            if result in (n, f(n), g(n), f(g(n))):
                continue
            if test:
                prompt = (f"A register reads {n}. First {start}. Next {finish}. "
                          "Report the resulting integer alone.")
            elif n % 2:
                prompt = f"Start at {n}. First {start}. Then {finish}. Give only the final integer."
            else:
                prompt = (f"The counter starts at {n}. Step one is to {start}. "
                          f"Step two is to {finish}. What number remains? Just the integer.")
            yield prompt, str(result)
            remaining -= 1
            if not remaining:
                break
        if remaining:
            raise ValueError("Insufficient nontrivial calculation examples")


def _routes(test):
    names = ("Elm", "Cove", "Mill", "Rose", "Oak") if test else ("Pine", "Lake", "Hill", "Park", "Bay")
    rng = Random(3037 if test else 3031)
    for first, second in _orders(test):
        a, b = _ROADS[first], _ROADS[second]
        remaining = 3 if test else 16
        for _ in range(4096):
            # Each color is a permutation, so the inverse path must be unique.
            links = {color: dict(zip(names, rng.sample(names, len(names)), strict=True))
                     for color in sorted((a, b))}
            source = rng.choice(names)
            x, y = links[a], links[b]
            result = y[x[source]]
            if len({source, x[source], y[source], result, x[y[source]]}) != 5:
                continue
            reverse = {color: {v: k for k, v in table.items()} for color, table in links.items()}
            if reverse[a][reverse[b][result]] != source:
                raise ValueError("Route oracle disagrees")
            shown = rng.sample(names, len(names))
            table = "\n".join(f"{name}: " + ", ".join(f"{color} to {edges[name]}"
                               for color, edges in links.items()) for name in shown)
            question = (f"Leave {source} via {a}, then take {b}. Which stop do you reach? Name only."
                        if test else f"Start at {source}. Follow {a} then {b}. Give only the final stop.")
            yield f"Routes by stop\n{table}\n{question}", result
            remaining -= 1
            if not remaining:
                break
        if remaining:
            raise ValueError("Insufficient unambiguous routes")


def _rows(test):
    for prompt, source, cases in _programs(test):
        checks = ""
        if test:
            checks = "\n".join(
                f"values = {values!r}\nresult = process(values)\n"
                f"assert type(result) is {type(expected).__name__} and repr(result) == {repr(expected)!r}"
                for (values,), expected in cases)
        yield "code", prompt, source, checks
    for family in (_numbers, _routes):
        for prompt, answer in family(test):
            yield "reason", prompt, answer, ""


def _checked(test):
    rows = list(_rows(test))
    size = 24 if test else 256
    if (len(rows) != 2*size or sum(s == "code" for s, *_ in rows) != size
            or len({normal(q) for _, q, _, _ in rows}) != len(rows)):
        raise ValueError("Missing or duplicated task")
    tokenizer = Tokenizer()
    for _, prompt, answer, _ in rows:
        for text, limit in ((prompt, 256), (answer, 96)):
            tokens = tokenizer.encode(text)
            if not tokens or len(tokens) > limit or tokenizer.decode(tokens) != text:
                raise ValueError("Invalid task encoding")
    return rows


def training():
    return [(suite, prompt, answer) for suite, prompt, answer, _ in _checked(False)]


def held():
    return [dict(id=f"nano30-{suite}-{i:02d}", suite=suite, prompt=q, expected=a, tests=t)
            for i, (suite, q, a, t) in enumerate(_checked(True), 1)]


def verify():
    """Verify only these authored references in the project's mandatory sandbox."""
    from model.nano20 import verify_code
    records = [(source, cases) for test in (False, True) for _, source, cases in _programs(test)]
    if len(records) != 280 or len({src for src, _ in records}) != len(records):
        raise ValueError("Training and evaluation programs must be distinct")
    return verify_code.check(records)
