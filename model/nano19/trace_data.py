"""Independent, deterministic counterfactual pairs for short Python functions."""
import json
import re
from pathlib import Path
from random import Random
from typing import NamedTuple

from . import trace


class Action(NamedTuple):
    code: str
    oracle: object
    phrases: str


def _cases(k):
    # Each label has independent behavior witnesses. The vertical bar in code
    # denotes an intermediate assignment, not part of the emitted Python.
    return [
        ("int", Action("x + k", lambda x: x + k,
                       "adds k to its input|returns the input plus k|increases the argument by k"),
         Action("x - k", lambda x: x - k,
                "subtracts k from its input|returns the input minus k|decreases the argument by k")),
        ("int", Action("x * k", lambda x: k * x,
                       "multiplies its input by k|returns k times its argument|scales the input by k"),
         Action("x // k", lambda x: divmod(x, k)[0],
                "floor divides by k|returns the floor quotient for divisor k|uses integer division by k")),
        ("int", Action("x % k", lambda x: divmod(x, k)[1],
                       "returns the remainder modulo k|computes the remainder after division by k|takes the input modulo k"),
         Action("x // k", lambda x: divmod(x, k)[0],
                "uses floor division by k|returns the quotient rounded down for divisor k|floor divides its argument by k")),
        ("int", Action("x ** 2", lambda x: x * x,
                       "squares its argument|returns the square of its input|raises the input to the second power"),
         Action("x ** 3", lambda x: x * x * x,
                "cubes its argument|returns the cube of its input|raises the input to the third power")),
        ("int", Action("abs(x)", lambda x: x if x >= 0 else -x,
                       "returns the absolute value|computes the magnitude of the input|removes the sign"),
         Action("-x", lambda x: 0 - x,
                "negates the input|reverses the sign|returns the additive inverse")),
        ("int", Action("x >= k", lambda x: not x < k,
                       "checks whether the input is at least k|returns true exactly when the input is greater than or equal to k|tests for a value of k or more"),
         Action("x > k", lambda x: not x <= k,
                "checks whether the input is greater than k|returns true exactly when the input is strictly above k|tests for a value over k")),
        ("int", Action("x <= k", lambda x: not x > k,
                       "checks whether the input is at most k|returns true exactly when the input is less than or equal to k|tests for a value of k or less"),
         Action("x < k", lambda x: not x >= k,
                "checks whether the input is less than k|returns true exactly when the input is strictly below k|tests for a value under k")),
        ("int", Action("x > k", lambda x: x - k > 0,
                       "checks whether the input exceeds k|returns true exactly when the input is above k|checks for a number greater than k"),
         Action("x < k", lambda x: k - x > 0,
                "checks whether the input falls below k|returns true exactly when the input is below k|checks for a number less than k")),
        ("int", Action("x % 2 == 0", lambda x: not bool(x & 1),
                       "checks for an even number|returns true exactly when the input is even|tests whether its argument is even"),
         Action("x % 2 == 1", lambda x: bool(x & 1),
                "checks for an odd number|returns true exactly when the input is odd|tests whether its argument is odd")),
        ("int", Action("x == k", lambda x: not bool(x - k),
                       "checks for equality with k|returns true exactly when the input equals k|checks whether the input is equal to k"),
         Action("x != k", lambda x: bool(x - k),
                "checks for inequality with k|returns true exactly when the input differs from k|checks whether the input is not equal to k")),
        ("pair", Action("x + y", lambda x, y: sum((x, y)),
                        "adds its two arguments|returns the sum of both numbers|adds the inputs together"),
         Action("x * y", lambda x, y: x * y,
                "multiplies its two arguments|returns the product of both numbers|multiplies the inputs together")),
        ("pair", Action("max(x, y)", lambda x, y: x if x >= y else y,
                        "returns the larger argument|returns the maximum of two numbers|picks the greater value"),
         Action("min(x, y)", lambda x, y: x if x < y else y,
                "returns the smaller argument|returns the minimum of two numbers|picks the lesser value")),
        ("pair", Action("x - y", lambda x, y: x + (-y),
                        "subtracts the second argument from the first|returns the first minus the second|reduces the first number by the second"),
         Action("y - x", lambda x, y: y + (-x),
                "subtracts the first argument from the second|returns the second minus the first|reduces the second number by the first")),
        ("pair", Action("x", lambda x, y: x,
                        "returns the first argument|ignores the second argument|keeps only the first input"),
         Action("y", lambda x, y: y,
                "returns the second argument|ignores the first argument|keeps only the second input")),
        ("list", Action("x[0]", lambda x: next(iter(x)),
                        "returns the first item of a nonempty list|returns the first element|gets the first item"),
         Action("x[-1]", lambda x: next(reversed(x)),
                "returns the last item of a nonempty list|returns the last element|gets the last item")),
        ("list", Action("len(x)", lambda x: sum(1 for _ in x),
                        "returns the length of the list|counts the elements|returns the number of items"),
         Action("sum(x)", lambda x: sum(x),
                "returns the sum of the list|adds up the elements|returns the total of all items")),
        ("str", Action("x.lower()", lambda x: x.lower(),
                       "converts text to lowercase|returns the lowercase string|makes all letters lowercase"),
         Action("x.upper()", lambda x: x.upper(),
                "converts text to uppercase|returns the uppercase string|makes all letters uppercase")),
        ("str", Action("x.lstrip()", lambda x: x.lstrip(),
                       "strips leading whitespace|removes spaces from the left only|trims the start of the string"),
         Action("x.rstrip()", lambda x: x.rstrip(),
                "strips trailing whitespace|removes spaces from the right only|trims the end of the string")),
        ("int", Action("x + k|t * 2", lambda x: 2 * x + 2 * k,
                       "adds k then doubles the result|doubles the sum of its input and k|adds k before doubling"),
         Action("x * 2|t + k", lambda x: x + x + k,
                "doubles then adds k|adds k to double the input|doubles the argument before adding k")),
        ("int", Action("x - k|t * 2", lambda x: 2 * x - 2 * k,
                       "subtracts k then doubles the result|doubles the difference between the input and k|subtracts k before doubling"),
         Action("x * 2|t - k", lambda x: x + x - k,
                "doubles then subtracts k|subtracts k from double the input|doubles the argument before subtracting k")),
    ]


_NAMES = ("alder birch cedar hazel willow maple ash fir palm beech elm walnut juniper "
          "lake river sand dune wave snow mist frost rain cloud pine rose sage coral").split()
_DEV_NAMES = "orbit juno solstice mars neptune pluto luna terra venus ceres astra".split()


def _witnesses(kind, k):
    if kind == "list":
        return [([8, 2, -7],), ([9],), ([-1, 3],), ([0, 4, 7, 0],)]
    if kind == "str":
        return [("  MoOn  ",), ("",), ("Hi",), ("\tMixed text ",)]
    if kind == "pair":
        return [(-2, 7), (5, 5), (0, 0), (0, 3), (9, -4), (k + 1, k - 3)]
    return [(v,) for v in (-k - 1, -k, -1, 0, 1, 2, k - 1, k, k + 1)]


def _code(name, action, k, params, tmp, style):
    code = action.code
    if code in ("min(x, y)", "max(x, y)") and style % 2:
        code = "x if x " + ("<" if code.startswith("min") else ">") + " y else y"
    if code == "x ** 2" and style % 2:
        code = "x * x"
    if style % 4 == 3 and code in ("x + k", "x * k"):
        code = "k " + code[2] + " x"
    # Replace placeholders as tokens, preserving library names and methods.
    variables = {"k": str(k), "x": params[0], "y": params[-1], "t": tmp}
    code = re.sub(r"\b[kxyt]\b", lambda match: variables[match[0]], code)
    sep = "\n    "
    if "|" in code:
        prep, out = code.split("|")
        body = f"{tmp} = {prep}{sep}return {out}"
    elif style % 4 == 1:
        body = f"{tmp} = {code}{sep}return {tmp}"
    elif style % 4 == 2 and any(s in code for s in (" > ", " >= ", " < ", " <= ", " == ", " != ")) and " if " not in code:
        body = f"if {code}:{sep}    return True{sep}return False"
    else:
        body = f"return {code}"
    start = " " if style % 4 == 0 and "\n" not in body else sep
    return f"def {name}({', '.join(params)}):{start}{body}"


def _question(action, k, index, dev, args=None):
    if args:
        inputs = ", ".join(map(str, args))
        out = action.oracle(*args)
        if dev:
            return f"Which implementation produces {out} when given {inputs}?"
        if index % 2:
            noun = "input" if len(args) == 1 else "inputs"
            return f"For {noun} {inputs}, which function gives {out}?"
        condition = "on input" if len(args) == 1 else "for inputs"
        return f"Which function returns {out} {condition} {inputs}?"
    prefix = (("Could you identify the implementation that", "Please choose the routine that")
              if dev else ("Which function", "Which definition", "Pick the function that",
                           "Which of these functions", "Identify the function that"))
    clause = action.phrases.split("|")[index % 3]
    clause = " ".join(str(k) if w == "k" else w for w in clause.split())
    lead = prefix[index % len(prefix)]
    end = "?" if lead.startswith(("Which", "Could")) else "."
    return f"{lead} {clause}{end}"


def _groups(dev):
    rng = Random(8912 if dev else 8911)
    for family in range(len(_cases(3))):
        for row in range(2 if dev else 32):
            k = rng.randrange(26, 45) if dev else rng.randrange(3, 25)
            kind, a, b = _cases(k)[family]
            probes = _witnesses(kind, k)
            distinguishing = [p for p in probes if a.oracle(*p) != b.oracle(*p)]
            if not distinguishing:
                raise ValueError("missing contrast")
            concrete = kind in ("int", "pair") and (row == 1 if dev else row >= 24)
            args = rng.choice(distinguishing) if concrete else None
            names = rng.sample(_DEV_NAMES if dev else _NAMES, 2)
            variables = ("datum count sample left right" if dev else "x y n v item arg data a b num").split()
            params = rng.sample(variables, 2 if kind == "pair" else 1)
            tmp = rng.choice(("stage", "interim") if dev else ("t", "result", "mid", "out"))
            style = rng.randrange(4)
            group = []
            for chosen in (a, b):
                q = _question(chosen, k, row + family, dev, args)
                for order in ((a, b), (b, a)):
                    code = "\n\n".join(_code(n, act, k, params, tmp, style) for n, act in zip(names, order))
                    if row % 3 == 1:
                        code = f"```python\n{code}\n```"
                    prompt = f"{q}\n{code}" if (row + family) % 2 else f"{code}\n{q}"
                    answer = names[order.index(chosen)]
                    parsed_q, definitions = trace.parse(prompt)
                    for (name, _, expr), act in zip(definitions, order):
                        if (name == answer) != (act is chosen):
                            raise ValueError("answer mismatch")
                        for p in probes:
                            observed, expected = trace.value(expr, p), act.oracle(*p)
                            if type(observed) is not type(expected) or observed != expected:
                                raise ValueError(f"source mismatch {prompt!r} for {p!r}")
                    group.append((prompt, answer, parsed_q, definitions, concrete))
            yield group


def train(held, folder):
    """Fit only on admitted training rows. Holdouts never contribute vocabulary."""
    seen, patterns = set(), {}
    train_pairs, dev_pairs = [], []
    for dev, pairs in ((False, train_pairs), (True, dev_pairs)):
        for group in _groups(dev):
            keys = {" ".join(row[0].casefold().split()) for row in group}
            if len(keys) != len(group) or seen & keys or any(held.matches(row[0]) for row in group):
                continue
            seen.update(keys)
            for prompt, answer, question, definitions, concrete in group:
                pairs.append((prompt, answer))
                if dev or concrete:
                    continue
                key, number = trace.phrase(question)
                key = f"{definitions[0][1]}:{key}"
                for name, arity, expr in definitions:
                    if name == answer:
                        target = trace.pattern(arity, expr, number)
                        if patterns.setdefault(key, target) != target:
                            raise ValueError(f"conflicting training evidence for {key}")
    weights = {"patterns": patterns}
    for q, a in train_pairs:
        if trace.predict(weights, q) != a:
            raise ValueError(f"inconsistent training answer {q!r}")
    correct = sum(trace.predict(weights, q) == a for q, a in dev_pairs)
    stats = {"train": len(train_pairs), "dev": len(dev_pairs), "dev_correct": correct,
             "patterns": len(patterns)}
    Path(folder, "trace.json").write_text(json.dumps(weights, sort_keys=True, indent=2) + "\n")
    return stats, train_pairs, dev_pairs
