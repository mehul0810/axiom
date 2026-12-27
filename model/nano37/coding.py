"""Contrast selecting, editing and transforming every item without parsing instructions."""
from collections import Counter
from itertools import product

from model.nano36 import coding as prior
from model.nano36.coding import Tokenizer, affine, filters, normal, programs

# Earlier references sometimes use different identifiers or equivalent syntax.
# Reserve whole behaviors across all output orders, even when source hashes differ.
_RESERVED = {
    "filter": {("2", "include", "double"), ("2", "exclude", "triple"),
               ("3", "include", "negate")},  # 3.0
    "conditional": {("2", "include", "increment")},  # 3.1
}
_HELD = ("double", "square", "increment")
# Zero contributes nothing. Summing every square is identical to 3.0's
# reserved sum of squares after dropping zero, even with a different AST.
_NONZERO_SUM = ("map", "1", "all", "square", "sum")
# Unit shifts have a single label under affine, including +/-1.
_ALL = tuple(k for k in prior._MAP if k not in ("increment", "decrement"))


def _labels(dev):
    if not dev:
        for s in prior._labels(False):
            if s[0] != "filter" or s[1:4] not in _RESERVED["filter"]:
                yield s
        for sign, amount, mode in product(("add", "subtract"), prior._AMOUNTS, programs.MODES):
            yield "affine", "1", sign, amount, mode
        for transform, mode in product(_ALL, programs.MODES):
            slots = "map", "1", "all", transform, mode
            if slots != _NONZERO_SUM:
                yield slots
    for family, k, action, transform, mode in prior._labels(False):
        if family != "filter" or transform == "identity":
            continue
        if (k, action, transform) in _RESERVED["conditional"]:
            continue
        if (k == "8" and transform in _HELD) == dev:
            yield "conditional", k, action, transform, mode


def _validate(slots):
    if (not isinstance(slots, (list, tuple)) or len(slots) != 5
            or any(type(x) is not str for x in slots) or slots[4] not in programs.MODES):
        raise ValueError("Expected five compatible program fields")
    family, k, op, arg, mode = slots
    if family == "affine" and k == "1" and op in ("add", "subtract") and arg in prior._AMOUNTS:
        return
    if family == "map" and (k, op) == ("1", "all") and arg in _ALL:
        return
    if family == "conditional" and arg != "identity":
        prior._arguments(("filter", k, op, arg, mode))
    else:
        prior._arguments(slots)


def render(slots):
    """Validate every symbol before constructing a bounded Python expression."""
    _validate(slots)
    family, k, op, arg, mode = slots
    if family == "filter" or (family == "affine" and k != "1"):
        return prior.render(slots)
    if family == "affine":
        expr = "n " + ("+ " if op == "add" else "- ") + arg
    else:
        expr = prior._MAP[arg]
        if family == "conditional":
            compare = "==" if op == "include" else "!="
            expr += f" if n % {k} {compare} 0 else n"
    wrapper = programs._WRAPPERS[programs.MODES.index(mode)]
    return "def process(values):\n    return " + wrapper.format(expr + " for n in values")


def _checks(slots):
    _validate(slots)
    family, k, op, arg, mode = slots
    if family == "filter" or (family == "affine" and k != "1"):
        return prior._checks(slots)
    if family == "affine":
        shift = int(arg) if op == "add" else -int(arg)
        return [([list(xs)], programs.oracle(1, shift, mode, xs)) for xs in prior._INPUTS]
    # Use the existing independent mapping oracle on one number at a time.
    # A divisor of one makes its selection unconditional.
    tests = []
    for xs in prior._INPUTS:
        out = []
        for x in xs:
            selected = family == "map" or ((x // int(k)) * int(k) == x) == (op == "include")
            out.append(filters._oracle(1, True, prior._MAP[arg], "sum", [x]) if selected else x)
        answer = programs.oracle(1, 0, mode, out)
        tests.append(([list(xs)], answer))
    return tests


def _descriptions(slots):
    family, k, op, arg, mode = slots
    goal, order, target, _, result = affine._OUTPUTS[mode]
    if mode == "sum":
        goal = "the sum of the results, or zero if empty"
    if family in ("filter", "conditional"):
        verb, item = filters._MAPS[prior._MAP[arg]]
        relation = "is" if op == "include" else "is not"
        cond = "==" if op == "include" else "!="
        rule = f"{relation} divisible by {k}"
        others = "Discard the other numbers" if family == "filter" else "Keep the other numbers unchanged"
        other = "skip it" if family == "filter" else "use the original number"
        if family == "filter" and mode == "forward":
            order = "Keep the selected results in input order."
        yield (f"Write process(values) in Python. For each integer in the list that {rule}, use {item}. "
               f"Otherwise {other}. Return {goal}.")
        yield (f"Hi! I'm working with a list of integers. If a value {rule}, replace it with {item}. "
               f"Otherwise {other}. Could process(values) return {target}? Python only.")
        yield (f"Python process(values) accepts a list of integers. For the group where n % {k} {cond} 0, "
               f"{verb}. {others}. {order} Return the result.")
        yield (f"Write only the Python function process(values). Walk the list of integers in order. "
               f"If an entry {relation} a multiple of {k}, use {item}. If it fails this test, {other}. "
               f"I need {goal}.")
        if family == "filter":
            return
        group = "multiples" if op == "include" else "nonmultiples"
        yield (f"Write process(values) in Python. Within a list of integers, change only {group} of {k}. "
               f"For those, {verb}. Leave all others untouched. Return {goal}.")
        yield (f"Can I get a Python function called process(values) for integer lists? Keep every item. "
               f"Whenever a number {rule}, replace it with {item}. I want {result}.")
        yield (f"Implement process(values). Convert every integer n to {prior._MAP[arg]} if n % {k} {cond} 0, "
               f"else keep n itself. Return {target}. Just Python.")
        yield (f"Hi, please edit the {group} of {affine._WORDS[int(k)]} in my list of integer readings. "
               f"For that group, {verb}. Don't drop or change any other reading. Return {goal}. "
               "Please send Python code only for process(values).")
        return

    if family == "map":
        verb, item = filters._MAPS[prior._MAP[arg]]
        formula = prior._MAP[arg]
        instruction = verb
    else:
        prep, sign, desc = ("to", "+", "plus") if op == "add" else ("from", "-", "minus")
        verb = f"{op} {arg} {prep} each number"
        item = f"the number {desc} {arg}"
        formula = f"n {sign} {arg}"
        instruction = f"{op} {affine._WORDS[int(arg)]} {prep} each number"
        if k != "1":
            verb = f"multiply each number by {k} and then {op} {arg} {prep} each product"
            item = f"the product of the number and {k}, {desc} {arg}"
            formula = f"{k} * {formula}"
            instruction = f"multiply each number by {affine._WORDS[int(k)]}, then {op} {arg} {prep} each product"
    yield f"Write process(values) in Python. Given a list of integers, {verb}. Return {goal}."
    yield f"Could you write process(values) in Python for my integer list? Please {instruction}. I'd like {target}."
    yield f"Python only. Define process(values) on integer lists. Compute {formula} for every n. {order} Return the result."
    yield f"Implement process(values) for integer lists. For each entry use {item}. Send Python code returning {goal}."
    if family == "affine" and k != "1":
        return
    yield f"Write Python function process(values) that takes a list of integers. Please {verb} and return {target}."
    yield f"I need {result}. For every number in the list use {item}. Can you send just Python process(values)?"
    yield f"Define process(values) in Python for a list of integers. For each input n, output {formula}. Return {goal}."
    yield f"Hi, would you {instruction} in my integer list? I want {goal}. Please send process(values) in Python."


def examples():
    labels = list(_labels(False))
    accepted = set(labels)
    rows = [(q, s) for q, s in prior.examples() if s in accepted]
    rows.extend((q, s) for s in labels for q in _descriptions(s))
    return rows


def unsupported():
    """Defer instructions whose complete outputs the restricted renderer cannot represent."""
    rows = []
    for k in range(2, 8):
        for clause in (f"remove the first {k} entries, then double every remaining entry",
                       f"return a list of sums of all consecutive windows of length {k}, in order",
                       f"rotate all entries {k} positions to the left",
                       f"return the running sums after adding {k} to every number",
                       f"count the distinct multiples of {k} in the list",
                       f"subtract {k} from every entry and remove duplicates in order",
                       f"return the largest {k} values in descending order",
                       f"multiply each entry by the sum of its zero-based index and {k}"):
            rows.append(f"Write process(values) in Python. Given a list of integers, {clause}. Code only.")
            rows.append(f"Could you {clause} for my integer list? Please send only Python code for process(values).")
    return rows


def development():
    pairs = []
    for slots in _labels(True):
        _, k, action, arg, mode = slots
        condition = "divisible" if action == "include" else "not divisible"
        verb, item = filters._MAPS[prior._MAP[arg]]
        output = {"forward":"a list in the original sequence",
                  "reverse":"a list from the last input position to the first",
                  "ascending":"a list arranged in nondecreasing numerical order",
                  "sum":"the total of all final values, zero for an empty list"}[mode]
        one = (f"Python task for process(values). Start with a list of signed integers. "
               f"An entry is eligible if it is {condition} by {k}. Replace eligible entries by {item}. "
               f"Copy every remaining entry as is. Return {output}. Function only.")
        two = (f"Hi! I need {output} from some integer readings. For readings {condition} by {k}, "
               f"please {verb}. Everything else should carry through unmodified. "
               "Can you send just the Python definition for process(values)?")
        pairs.append(((one, slots), (two, slots)))
    return pairs


def development_cases():
    cases = []
    for pair in development():
        for style, (prompt, slots) in zip(("specification", "email"), pair, strict=True):
            cases.append(dict(id=f"nano37-dev-{len(cases):03d}", suite="code", prompt=prompt,
                              expected=render(slots), tests=filters._assertions(_checks(slots)), style=style))
    return cases


def _reserved_behaviors():
    """Represent earlier withheld operations on the same input packet as new programs."""
    yield _NONZERO_SUM
    yield from prior._labels(True)
    for family, cases in _RESERVED.items():
        for triple, mode in product(sorted(cases), programs.MODES):
            yield family, *triple, mode
    for pair, mode in product(sorted(set(programs.RESERVED) | affine._DEV), programs.MODES):
        scale, shift = pair
        yield "affine", str(scale), "add" if shift > 0 else "subtract", str(abs(shift)), mode
    for transform, mode in product(prior._MAP, programs.MODES):
        yield "filter", "6", "exclude", transform, mode


def verify():
    """Reject incomplete supervision, duplicated effects and overlap before execution."""
    from evals.nano30_tasks import admissible
    from model.nano16.prepare import shape
    from model.nano20 import verify_code
    from model.nano21.prepare import Filter

    train = examples()
    pairs = development()
    dev = [row for pair in pairs for row in pair]
    labels, held = list(_labels(False)), list(_labels(True))
    counts = {s: 20 if s[0] == "filter" or (s[0] == "affine" and s[1] != "1") else 8 for s in labels}
    refusals = unsupported()
    if (len(labels) != 1283 or len(held) != 24 or len(set(labels + held)) != 1307
            or Counter(s for _, s in train) != counts or len(refusals) != 96
            or Counter(s for _, s in dev) != {s: 2 for s in held}
            or any(a != b for (_, a), (_, b) in pairs)):
        raise ValueError("Missing or misplaced program contrasts")
    records = [(render(s), _checks(s)) for s in labels + held]
    outputs = {repr(tests) for _, tests in records}
    if (len({code for code, _ in records}) != len(records) or len(outputs) != len(records)
            or not outputs.isdisjoint(repr(_checks(s)) for s in _reserved_behaviors())
            or any(admissible(code) is None for code, _ in records)):
        raise ValueError("Indistinct or invalid programs")
    seen, tokenizer = set(), Tokenizer()
    for prompt, slots in train + dev + [(q, None) for q in refusals]:
        programs.check_text(tokenizer, prompt, render(slots) if slots else ".")
        if normal(prompt) in seen:
            raise ValueError("Duplicate coding prompt")
        seen.add(normal(prompt))
    cases = filters.development_cases() + prior.development_cases() + development_cases()
    reserved = Filter({shape(row["prompt"]) for row in cases})
    if any(reserved.matches(shape(q)) for q, _ in train) or any(reserved.matches(shape(q)) for q in refusals):
        raise ValueError("Coding development prompt overlap")
    return verify_code.check(records)
