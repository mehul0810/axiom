"""Paired Python lessons with held-out signatures, instructions and program bodies."""
from collections import defaultdict
from itertools import product
from random import Random
import unicodedata

from model.nano.tokenizer import Tokenizer
from model.nano11.sources import normal
from model.nano20 import code_data as old, programs

TRAIN, DEV = 12288, 128


def _cased(c):
    return c.lower() != c.upper()


def _word_end(s, i):
    # Unicode final sigma considers adjacent cased letters after skipping
    # ignorable characters. These are the ignorable forms in the probe alphabet.
    def neighbor(chars):
        for c in chars:
            if c not in "'’.:" and unicodedata.category(c) not in {"Mn", "Me", "Cf", "Lm", "Sk"}:
                return _cased(c)
        return False

    return neighbor(reversed(s[:i])) and not neighbor(s[i+1:])


def _case(s, mode):
    pieces = []
    for i, c in enumerate(s):
        if mode == "title" and (i == 0 or not _cased(s[i-1])):
            pieces.append(c.title())
        elif c == "Σ" and _word_end(s, i):
            pieces.append("ς")
        elif mode == "swapcase":
            pieces.append(c.swapcase())
        else:
            pieces.append(c.lower())
    return "".join(pieces)


def _reference(chain, args):
    value = args[0]
    for label in chain:
        if label in ("lower", "title", "swapcase"):
            value = _case(value, label)
        else:
            extra = args[1:] if programs.rules()[label][2] else ()
            value = old._REFERENCE[label](value, *extra)
    return value


def _probes(kind, second, rng):
    # Each pair shares ten inputs with fixed boundary cases and fresh probes.
    n = rng.randint(4, 50)
    scalars = [0, 1, -1, 2, -2, n, -n, n+1, 1-n, 2*n]
    lists = [[], [0], [n], [-n], [0, -1, 1, -1, 0], [n, n, n], [3, -4, 2, -4],
             [-2, -1, 0, 1, 2, n], [n, -n, n, 0, -n],
             [rng.randint(-n, n) for _ in range(12)]]
    texts = ["", " ", "\n\t", "AaA", "Σ ΟΣ ΣΟΣ", "  Bird's eye  ", "  12 A-2\t5a ",
             "ßé zÉ 21²", "iΣ\u0301 αΣA", "".join(rng.choices("aABC-- 13\tΩΣé", k=16))]
    left = {"int": scalars, "list": lists, "str": texts}[kind]
    right = {"int": [0, -1, n, 2, 1, -n, 3, 0, 2, -3],
             "list": [[], [0], [], [n], [1], [n], [-4], [0, -2], [n, n], [-1, 0, 1]],
             "str": ["", " ", "Z", "A", "Σ", "eye", "  ", "é", "Σ", "a"]}.get(second)
    return [(x,) for x in left] if right is None else list(zip(left, right, strict=True))


def _checks(chain, inputs):
    records = []
    for args in inputs:
        expected = _reference(chain, args)
        actual = programs.apply(chain, args)
        if type(expected) is not type(actual) or expected != actual:
            raise ValueError(f"Independent reference failed for {chain} on {args!r}")
        records.append((args, expected))
    return records


def _body(chain):
    return programs.render(chain, "f(x, k)", ["x", "k"])


def _pools():
    earlier = set(old._chains()) | set(old.previous._chains())
    bodies = {_body(c) for c in earlier}
    # Hold out families, rather than choosing a random subset of training rows.
    groups = (
        ("words swapcase casefold", "distinct backwards alphabetize palindrome"),
        ("alnum no_digits no_spaces", "upper lower swapcase title"),
        ("offset scale", "evens odds negatives positives nonzero"),
        ("reverse ascending descending", "positives negatives evens odds"),
        ("word_count length count total", "half cube negate"),
        ("plus minus times", "absolute", "increment decrement", "double triple"),
        ("words distinct alphabetize", "trim swapcase title initials", "backwards length"),
        ("compact letters alnum no_digits", "swapcase casefold", "distinct backwards length"),
        ("trim spaces", "swapcase title casefold", "prefix contains suffix occurrences"),
        ("offset scale", "positives negatives evens odds", "ascending descending total"),
        ("unique magnitudes", "above below exclude at_least at_most", "reverse total squares doubles"),
        ("left right", "positives negatives nonzero", "unique reverse squares"),
        ("increment decrement half negate", "double triple", "plus minus times"),
        ("absolute half cube", "increment decrement", "square double triple"),
        ("plus minus times", "increment decrement", "half square cube"),
        ("word_count length count total", "increment decrement", "square double triple"),
    )
    held = set()
    for group in groups:
        for chain in product(*(s.split() for s in group)):
            if programs.types(chain) and _body(chain) not in bodies:
                held.add(chain)
                bodies.add(_body(chain))
    return sorted(earlier), sorted(held)


def _alternatives(pool):
    # Prefer a single changed requirement under the same typed signature.
    groups = defaultdict(list)
    for chain in pool:
        groups[programs.types(chain)].append(chain)
    choices = {}
    for chain in pool:
        compatible = [other for other in groups[programs.types(chain)] if other != chain]
        close = [other for other in compatible if len(chain) == len(other)
                 and sum(a != b for a, b in zip(chain, other)) == 1]
        choices[chain] = close or compatible
    return choices


_CONTEXTS = ("meter order profile reply inventory wallet library group comment event task invoice "
             "workshop calendar parcel draft shipping distance store portfolio player album team "
             "trip article campaign contact catalog batch client branch table folder queue customer").split()
_VERBS = "prepare format adjust adapt transform revise compute update process derive convert evaluate".split()
_FIELDS = {
    "str": "label caption heading title name code message text summary note address tag".split(),
    "list": "scores counts totals values ratings quantities sizes distances readings weights amounts points".split(),
    "int": "score count price quantity size distance rating value level index balance duration".split(),
}
_PARAMS = {
    "str": "s raw line text content title field source phrase heading label message note".split(),
    "list": "xs items entries amounts values data sizes numbers scores sequence nums series".split(),
    "int": "x n units value count number index points total amount size cost".split(),
}
_EXTRAS = {"int": "k delta step factor limit bound".split(), "list": "other more extra".split(),
           "str": "key part pattern token".split()}
_DEV_PARAMS = {
    "int": ("initialValue currentLevel inputNumber", "secondValue otherNumber givenFactor"),
    "str": ("inputLine sourceText rawString", "searchPart otherText targetWord"),
    "list": ("sourceList inputValues collectedItems", "extraList additionalItems otherValues"),
}
_STYLES = (
    "Write a Python helper named {sig}. {desc} Only include the definition.",
    "Could you implement {sig} in Python? {desc}",
    "{desc} Use this Python signature exactly: def {sig}:",
    "Python task: {sig}\n{desc}\nReturn the complete function.",
    "I need a function called {sig} for my Python project. {desc}",
    "Provide just the Python code for {sig}. {desc}",
    "Please fill in this Python function.\ndef {sig}:\n    \"\"\"{desc}\"\"\"",
    "In Python, define {sig}. {desc} Keep the argument names unchanged.",
    "{desc}\nShow me a Python function with the signature {sig}.",
    "Can you give me the implementation of {sig}? {desc} Use Python.",
)
_DEV_STYLES = (
    "My Python module is missing {sig}. {desc} Supply the full definition.",
    "The public interface must remain {sig}. Write it in Python. {desc}",
    "{desc} Package that behavior in this Python function: {sig}.",
    "For a Python utility with the header def {sig}: here is the requirement. {desc}",
)
_REPAIRS = (
    "Fix this Python function without changing its signature. {desc}\n{broken}\n"
    "A failing check is assert {call} == {answer}. Return the complete corrected definition.",
    "Replace the incorrect function below. {desc}\n{broken}\n"
    "Expected {call} to give {answer}. Show the fixed Python function only.",
)

# Clarify cases where the previous short phrasing allowed multiple interpretations.
_PRECISE = {
    "distinct": ("keep just the first occurrence of each character in order",),
    "unique": ("keep just the first occurrence of each value in order",),
    "words": ("reverse the whitespace-separated words and join with single spaces",),
    "no_spaces": ("remove every literal space but keep tabs and newlines",),
    "spaces": ("trim both ends and collapse whitespace runs to single spaces",),
    "occurrences": ("count non-overlapping occurrences of operand as in str.count",),
    "remove": ("delete non-overlapping occurrences of operand",),
    "title": ("use Python title case",),
    "alnum": ("retain only alphanumeric characters",),
    "initials": ("join the first characters of the whitespace-separated words",),
    "prefix": ("check whether the text starts with operand",),
    "suffix": ("check whether the text ends with operand",),
    "common": ("keep entries found in operand without reordering or deduplicating",),
    "without": ("drop every element found in operand",),
    "word_count": ("count whitespace-separated words",),
}


def _signature(kind, second, out, rng, dev):
    context = rng.choice(_CONTEXTS)
    field = rng.choice(_FIELDS[kind])
    if dev:
        name = rng.choice(("derive", "check", "make", "build")) + context.title() + field.title()
        params = [rng.choice(_DEV_PARAMS[kind][0].split())]
        if second:
            params.append(rng.choice(_DEV_PARAMS[second][1].split()))
    else:
        stem = rng.choice(_VERBS)
        name = f"{stem}_{context}_{field}" if rng.randrange(4) else f"{context}_{field}"
        params = [rng.choice(_PARAMS[kind])]
        if second:
            params.append(rng.choice(_EXTRAS[second]))
    if rng.randrange(3):
        return f"{name}({', '.join(params)})", params
    args = [f"{p}: {old._ANNOT[t]}" for p, t in zip(params, (kind, second))]
    return f"{name}({', '.join(args)}) -> {old._ANNOT[out]}", params


def _pair(chain, alternatives, rng, dev):
    kind, second, out = programs.types(chain)
    inputs = _probes(kind, second, rng)
    first = _checks(chain, inputs)
    others = list(alternatives)
    rng.shuffle(others)
    for other in others:
        last = _checks(other, inputs)
        failures = [i for i, (a, b) in enumerate(zip(first, last)) if a != b]
        if failures:
            break
    else:
        return None
    probe = rng.choice(failures)
    sig, params = _signature(kind, second, out, rng, dev)
    name = sig.split("(")[0]
    bodies = [programs.render(c, sig, params) for c in (chain, other)]
    repair = not dev and rng.randrange(6) == 0
    style = rng.choice(_DEV_STYLES if dev else _REPAIRS if repair else _STYLES)
    words = {label: rng.choice(_PRECISE.get(label, old._PHRASES[label]))
             for label in sorted(set(chain + other))}
    connector = rng.choice((", then ", ". Next, ", ". After that, ", " and then "))
    intro = rng.choice(("Starting with {x} ({t}), ", "Given {x} of type {t}, ",
                        "For {x} ({t}), ", "On the input {x} ({t}), ", ""))
    if dev:
        intro = "Using {x} as the {t} input, "
    if " -> " not in sig and not intro:
        intro = "Given {x} ({t}), "
    if second and " -> " not in sig:
        intro = f"The arguments are {old._ANNOT[kind]} and {old._ANNOT[second]}, respectively. " + intro
    lessons = []
    for i, (ops, checks) in enumerate(((chain, first), (other, last))):
        steps = [words[label].replace("operand", params[-1]) for label in ops]
        if not dev:
            # The initial input has not been filtered yet.
            steps[0] = (steps[0].replace("how many characters remain","the number of characters")
                        .replace("how many remain","the number of values")
                        .replace("each remaining value","each value"))
        # Avoid issuing an imperative return before the final operation.
        steps[:-1] = [s.replace("return ", "compute ") for s in steps[:-1]]
        request = intro.format(x=params[0], t=old._ANNOT[kind]) + connector.join(steps)
        desc = request[0].upper() + request[1:] + "."
        if not steps[-1].startswith("return "):
            desc += " Return the result."
        args, answer = checks[probe]
        call = f"{name}({', '.join(map(repr, args))})"
        q = style.format(sig=sig, desc=desc, broken=bodies[1-i], call=call, answer=repr(answer))
        lessons.append((q, bodies[i], checks))
    return lessons, other


def build(held):
    """Generate paired turns and ordered probes. Sandbox each rendered program before use."""
    tok = Tokenizer()
    seen, names = set(), set()
    checks = []

    def rows(pool, count, dev):
        rng = Random(21037 if dev else 21031)
        choices = _alternatives(pool)
        rng.shuffle(pool)
        result = []
        used = set()
        for i in range(count * 4):
            chain = pool[i % len(pool)]
            options = choices[chain]
            if dev:
                if chain in used:
                    continue
                options = [c for c in options if c not in used]
            candidate = _pair(chain, options, rng, dev)
            if not candidate:
                continue
            pair, other = candidate
            name = pair[0][1].split("(")[0]
            prompts = {normal(q) for q, _, _ in pair}
            if name in names or len(prompts) != 2 or prompts & seen:
                continue
            if any(held.matches(q) or held.matches(a) or len(tok.encode(q))+len(tok.encode(a))+4 > 384
                   for q, a, _ in pair):
                continue
            for q, a, probes in pair:
                result.append((q, a))
                checks.append((a, probes))
            names.add(name)
            seen.update(prompts)
            if dev:
                used.add(chain)
                used.add(other)
            if len(result) == count:
                return result
        raise ValueError("Insufficient distinct verified Python pairs")

    training, validation = _pools()
    train = rows(training, TRAIN, False)
    dev = rows(validation, DEV, True)
    if sum(len(tok.encode(a))+1 for _, a in train) < 505000:
        raise ValueError("Insufficient program supervision")
    return train, dev, checks
