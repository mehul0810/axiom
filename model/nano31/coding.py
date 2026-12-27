"""Deterministic integer-list lessons. Only verify() executes authored code."""
from random import Random

from model.nano.tokenizer import Tokenizer
from model.nano11.sources import normal

# Each description has a rendered Python expression and an independent oracle.
_EDITS = (
    ("add one to it", "x + 1", lambda x: x - (-1)),
    ("subtract two from it", "x - 2", lambda x: x + (-2)),
    ("double it", "2 * x", lambda x: x + x),
    ("negate it", "-x", lambda x: 0 - x),
    ("square it", "x ** 2", lambda x: x * x),
    ("triple it", "3 * x", lambda x: x + x + x),
)

# Oracle selects by index instead of invoking the proposed slice.
_SLICES = (
    ("the first three entries", "[:3]", lambda i, n: i < 3),
    ("the last three entries", "[-3:]", lambda i, n: i + 3 >= n),
    ("everything except the first two", "[2:]", lambda i, n: i >= 2),
    ("everything except the last two", "[:-2]", lambda i, n: i + 2 < n),
    ("the entries at even indices", "[::2]", lambda i, n: i % 2 == 0),
    ("the entries at odd indices", "[1::2]", lambda i, n: i % 2 == 1),
    ("all but the first and last entries", "[1:-1]", lambda i, n: 0 < i < n - 1),
    ("the entries at indices divisible by three", "[::3]", lambda i, n: i % 3 == 0),
    ("the entries at indices 2, 5, 8 and so on", "[2::3]", lambda i, n: i % 3 == 2),
    ("at most the first three even-indexed entries", "[:6:2]", lambda i, n: i in (0, 2, 4)),
    ("the first, third and fifth available elements of the last six", "[-6::2]",
     lambda i, n: (i - max(0, n - 6)) in (0, 2, 4)),
)

_CONDITIONS = (
    ("positive", "x > 0", lambda x: x >= 1),
    ("negative", "x < 0", lambda x: x <= -1),
    ("even", "x % 2 == 0", lambda x: not x & 1),
    ("odd", "x % 2 != 0", lambda x: x & 1),
    ("divisible by three", "x % 3 == 0", lambda x: 3 * (x // 3) == x),
    ("greater than four", "x > 4", lambda x: x >= 5),
    ("less than minus two", "x < -2", lambda x: x <= -3),
    ("at least three", "x >= 3", lambda x: x > 2),
    ("at most minus four", "x <= -4", lambda x: x < -3),
    ("outside the closed interval [-3, 3]", "abs(x) > 3", lambda x: x < -3 or x > 3),
    ("between one and five inclusive", "1 <= x <= 5", lambda x: x in range(1, 6)),
)

# Pairs overlap. The left member is at index i and x is its right neighbor.
_PAIRS = (
    ("the sum", "values[i] + x", lambda a, b: sum((b, a))),
    ("left minus right", "values[i] - x", lambda a, b: a + (-b)),
    ("right minus left", "x - values[i]", lambda a, b: b + (-a)),
    ("the absolute difference", "abs(values[i] - x)", lambda a, b: max(a, b) - min(a, b)),
    ("the product", "values[i] * x", lambda a, b: b * a),
    ("the larger value", "max(values[i], x)", lambda a, b: a if a > b else b),
    ("the smaller value", "min(values[i], x)", lambda a, b: a if a < b else b),
    ("twice the left plus the right", "2 * values[i] + x", lambda a, b: a + a + b),
    ("the left plus twice the right", "values[i] + 2 * x", lambda a, b: a + b + b),
    ("the larger absolute value", "max(abs(values[i]), abs(x))", lambda a, b: max(a, b, -a, -b)),
    ("the smaller absolute value", "min(abs(values[i]), abs(x))", lambda a, b: sorted((abs(a), abs(b)))[0]),
)
_RANGES = (
    ("use every pair", "", lambda i, n: True),
    ("start only at even indices", " if i % 2 == 0", lambda i, n: not i & 1),
    ("start only at odd indices", " if i % 2 != 0", lambda i, n: i & 1),
    ("omit the first pair", " if i > 0", lambda i, n: i != 0),
    ("omit the last pair", " if i < len(values) - 2", lambda i, n: i + 2 != n),
    ("omit the first and last pairs", " if 0 < i < len(values) - 2", lambda i, n: i not in (0, n - 2)),
)
_OUTPUTS = (
    ("a list in original order", "[{}]", list),
    ("a list in reverse order", "[{}][::-1]", lambda xs: list(reversed(xs))),
    ("a list sorted from lowest to highest", "sorted({})", sorted),
    ("the sum of the results, zero for none", "sum({})", sum),
)
# Independently worded tasks and references. A reservation applies to every return mode.
_RESERVED = {
    "slice": {
        (0, 4): ("Square each of the first three entries, or all if fewer.", "x ** 2 for x in values[:3]"),
        (1, 3): ("Negate each entry among the last three, or all if fewer.", "-x for x in values[-3:]"),
    },
    "pair": {
        (1, 0): ("At each position with a successor, subtract that successor from the current element.",
                 "left - values[j + 1] for j, left in enumerate(values[:-1])"),
        (4, 1): ("Multiply neighbors in disjoint pairs starting at index zero. Ignore any unpaired value.",
                 "left * values[j + 1] for j, left in enumerate(values[:-1]) if j % 2 == 0"),
    },
    "edit": {
        (2, 0): ("Increase every even number by one. Leave odd numbers as they are.",
                 "x if x % 2 else x + 1 for x in values"),
        (1, 4): ("Replace each negative entry by its square. Leave nonnegative entries alone.",
                 "x if x >= 0 else x * x for x in values"),
    },
}


def _lesson(family, i, j):
    if family == "pair":
        op, expr, _ = _PAIRS[i]
        scope, mask, _ = _RANGES[j]
        return (f"For overlapping adjacent pairs, {scope}. Compute {op} per pair.",
                f"{expr} for i, x in enumerate(values[1:]){mask}")
    edit, expr, _ = _EDITS[j]
    if family == "slice":
        pick, part, _ = _SLICES[i]
        return (f"Select {pick}, taking only available entries. For each, {edit}.",
                f"{expr} for x in values{part}")
    label, condition, _ = _CONDITIONS[i]
    return (f"If an element is {label}, {edit}. Keep every other element unchanged.",
            f"{expr} if {condition} else x for x in values")


def _oracle(family, i, j, values):
    if family == "pair":
        calc, include = _PAIRS[i][2], _RANGES[j][2]
        return [calc(a, b) for k, (a, b) in enumerate(zip(values, values[1:])) if include(k, len(values))]
    apply = _EDITS[j][2]
    if family == "slice":
        use = _SLICES[i][2]
        return [apply(x) for k, x in enumerate(values) if use(k, len(values))]
    accept = _CONDITIONS[i][2]
    return [apply(x) if accept(x) else x for x in values]


def _prompt(test, rule, output, variant):
    if test:
        return (f"Implement process(values) in Python for an integer list indexed from zero. "
                f"{rule} Give back {output}. Code only.")
    forms = (
        "Write Python process(values). Input is a zero-indexed integer list. {} Return {}. Only code.",
        "For a list of integers, define process(values) in Python using zero-based indices. {} Return {}. Code only.",
        "Python only. Implement process(values) for integers in a list. Indices start at zero. {} Return {}.",
    )
    return forms[variant % len(forms)].format(rule, output)


def _inputs():
    rng = Random(3101)
    return [[], [0], [3, -2], [-2, 0, -2], [7] * 6, [1, 5, 4, 0, -2, -3, -4],
            [-5, -4, -3, -2, -1, 0], rng.sample(range(-12, 13), 25),
            rng.choices(range(-9, 9), k=17), rng.choices(range(-25, 26), k=18)]


def _programs(test):
    for family, reserved in _RESERVED.items():
        for i in range(11):
            for j in range(6):
                if ((i, j) in reserved) != test:
                    continue
                rule, body = reserved[i, j] if test else _lesson(family, i, j)
                for k, (output, wrapper, reduce) in enumerate(_OUTPUTS):
                    prompt = _prompt(test, rule, output, i + j + k)
                    source = "def process(values):\n    return " + wrapper.format(body)
                    cases = [([xs], reduce(_oracle(family, i, j, xs))) for xs in _inputs()]
                    yield prompt, source, cases


def _checked(test):
    tok = Tokenizer()
    seen = set()
    for prompt, source, cases in _programs(test):
        if normal(prompt) in seen:
            raise ValueError("Duplicate coding lesson")
        seen.add(normal(prompt))
        for text, limit in ((prompt, 160), (source, 80)):
            ids = tok.encode(text)
            if not ids or len(ids) > limit or tok.decode(ids) != text:
                raise ValueError("Coding lesson does not fit")
        yield prompt, source, cases
    if len(seen) != (24 if test else 768):
        raise ValueError("Missing coding lessons")


def training():
    return [("code", q, a) for q, a, _ in _checked(False)]


def held():
    rows = []
    for i, (q, a, cases) in enumerate(_checked(True), 1):
        tests = "\n".join(f"result = process({xs!r})\n"
                          f"assert type(result) is {type(y).__name__} and repr(result) == {repr(y)!r}"
                          for (xs,), y in cases)
        rows.append(dict(id=f"nano31-code-{i:02d}", suite="code", prompt=q, expected=a, tests=tests))
    return rows


def verify():
    from model.nano20 import verify_code
    records = [(a, cases) for test in (False, True) for _, a, cases in _checked(test)]
    if len({a for a, _ in records}) != 792 or len({repr(cases) for _, cases in records}) != 792:
        raise ValueError("Duplicate program or behavior")
    return verify_code.check(records)
