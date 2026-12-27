"""Paraphrase families for one integer-list operation, with disjoint compositions."""
from collections import Counter
from itertools import product

from model.nano.tokenizer import Tokenizer
from model.nano11.sources import normal

# Withhold the entire affine transformation, in every order and aggregation.
RESERVED = ((2, -3), (3, 5), (4, -1), (5, 2), (6, -4), (7, 1))
MODES = ("forward", "reverse", "ascending", "sum")
_SCALES = range(2, 8)
_OFFSETS = (*range(-5, 0), *range(1, 6))
_WRAPPERS = ("[{}]", "[{}][::-1]", "sorted({})", "sum({})")
_WORDS = "zero one two three four five six seven".split()
_INPUTS = ((), (0,), (1,), (-1,), (2, -3, 1), (3, 3, 3),
           (-9, -1, -3, -6), (4, 0, 2, 0, 4), (-100, 90, 0, -27, 3),
           (7, -2, 8, 5, 1, -4, 9, 5, 11, 0))


def compositions():
    for scale, offset in product(_SCALES, _OFFSETS):
        if (scale, offset) not in RESERVED:
            yield scale, offset


def reference(scale, offset, mode, name):
    operator = "+" if offset > 0 else "-"
    expr = f"{scale} * {name} {operator} {abs(offset)} for {name} in values"
    return "def process(values):\n    return " + _WRAPPERS[MODES.index(mode)].format(expr)


def oracle(scale, offset, mode, values):
    """Compute outputs by repeated addition, independent of the emitted expressions."""
    converted = []
    total = 0
    for value in values:
        result = offset
        for _ in range(scale):
            result += value
        total += result
        if mode == "reverse":
            converted.insert(0, result)
        else:
            converted.append(result)
    if mode == "ascending":
        converted.sort()
    if mode not in MODES:
        raise ValueError("Unknown result mode")
    return total if mode == "sum" else converted


def checks(scale, offset, mode):
    return [([list(xs)], oracle(scale, offset, mode, xs)) for xs in _INPUTS]


def _descriptions(scale, offset, mode):
    n = MODES.index(mode)
    amount = abs(offset)
    verb, side, move, diff = (("add", "to", "increase", "more") if offset > 0 else
                              ("subtract", "from", "decrease", "less"))
    goal = ("a list in the original order", "a list in reverse order",
            "a list sorted in ascending order", "the sum of the results, zero if empty")[n]
    effect = ("Keep the list in input order.", "Reverse the resulting list.",
              "Sort the results from lowest to highest.", "Sum the results, using zero for an empty list.")[n]
    target = ("a list preserving the positions", "a list starting with the last result and working backwards",
              "a list from smallest to largest", "one total, or zero for no values")[n]
    instruction = ("return the new list without reordering it", "return the new list in reverse",
                   "return the new list sorted from low to high", "return their sum or zero for no entries")[n]
    factor = _WORDS[scale]
    shift = _WORDS[amount]
    yield (f"Write Python process(values) for an integer list. Multiply each number by {scale}, "
           f"then {verb} {amount} {side} each product. Return {goal}. Only code.")
    yield (f"Implement process(values) in Python. For every integer in the list, calculate "
           f"{scale} times its value and {move} that result by {amount}. {effect} Return the result. Code only.")
    yield (f"Given a list of integers, process(values) must return {target}. "
           f"Each result is {shift} {diff} than {factor} times its input. Python code only.")
    yield (f"Take each integer from values and multiply it by {factor}. Next, {move} the product "
           f"by {shift}. Finally, {instruction}. Define process(values) in Python. Code only.")
    yield (f"Python only. Define process(values) on a list of integers. For each element, "
           f"{verb} {amount} {side} the product of {scale} and that element. Return {goal}.")
    yield (f"I need process(values) for a list of integers. Scale each entry by a factor of {scale}. "
           f"Then {move} each scaled entry by {amount} and {instruction}. Just the Python function.")
    yield (f"Produce {goal} in process(values). For each input integer, first multiply by {scale} "
           f"and then {verb} {amount}. Give only the Python function for this list.")
    yield (f"Supply only a Python definition of process(values). Replace each integer in this list "
           f"with {scale} times its value. Then {verb} {shift} {side} each new value. "
           f"{effect} Return the result.")


def check_text(tokenizer, prompt, answer):
    for text, limit in ((prompt, 160), (answer, 80)):
        ids = tokenizer.encode(text)
        if not ids or len(ids) > limit or tokenizer.decode(ids) != text:
            raise ValueError("Invalid or overlong coding text")


def training():
    rows, seen, tokenizer = [], set(), Tokenizer()
    for scale, offset in compositions():
        for mode in MODES:
            source = reference(scale, offset, mode, "n")
            for prompt in _descriptions(scale, offset, mode):
                check_text(tokenizer, prompt, source)
                key = normal(prompt)
                if key in seen:
                    raise ValueError("Duplicate coding prompt")
                seen.add(key)
                rows.append(("code", prompt, source))
    counts = Counter(a for _, _, a in rows)
    if len(counts) != 216 or set(counts.values()) != {8}:
        raise ValueError("Incomplete coding curriculum")
    return rows


def verify():
    """Exercise distinct authored programs only in the project's isolated verifier."""
    from evals import nano32_code_cases
    from model.nano20 import verify_code
    records = [(reference(s, d, m, "n"), checks(s, d, m))
               for s, d in compositions() for m in MODES]
    if {a for _, _, a in training()} != {a for a, _ in records}:
        raise ValueError("Unchecked training function")
    records += nano32_code_cases.references()
    if len({s for s, _ in records}) != 240 or len({repr(t) for _, t in records}) != 240:
        raise ValueError("Repeated program or behavior")
    return verify_code.check(records)
