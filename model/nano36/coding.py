"""Factorized Python supervision for integer lists, with contrastive predicates."""
from collections import Counter
from itertools import product

from model.nano.tokenizer import Tokenizer
from model.nano11.sources import normal
from model.nano32 import coding as programs
from model.nano34 import coding as affine
from model.nano35 import coding as filters

# Labels are symbols, never interpolated Python from a model. The same grammar
# accepts unseen compositions without seeing a prompt or searching examples.
_MAP = {"identity": "n", "double": "2 * n", "negate": "-n", "absolute": "abs(n)",
        "square": "n * n", "increment": "n + 1", "triple": "3 * n", "decrement": "n - 1"}
_NUMBERS = tuple(map(str, range(2, 10)))
_AMOUNTS = tuple(map(str, range(1, 8)))
_WITHHELD = ("absolute", "square", "increment")
# Add signed multiples of every divisor, in nonmonotonic order. This catches
# reversed polarity and distinguishes all four output modes even for 8 and 9.
_INPUTS = (*filters._INPUTS[:8], (0, 9, -9, 18, 7, -8, 14, 8, -7, 16, 9, 0),
           (2, -3, -2, 0, -5, 4, -7, 6, 9, 5, 8, -1, -4, 3, 6, -8, 12, -9, 7))


def _arguments(slots):
    if (not isinstance(slots, (list, tuple)) or len(slots) != 5
            or not all(type(s) is str for s in slots)):
        raise ValueError("Expected five string slots")
    family, operand, action, argument, mode = slots
    if operand not in _NUMBERS or mode not in programs.MODES:
        raise ValueError("Invalid operand or output mode")
    if family == "affine" and action in ("add", "subtract") and argument in _AMOUNTS:
        return int(operand), (1 if action == "add" else -1)*int(argument), mode
    if family == "filter" and action in ("include", "exclude") and argument in _MAP:
        return int(operand), action == "include", _MAP[argument], mode
    raise ValueError("Incompatible program slots")


def render(slots):
    """Compile a prediction into the common, bounded process(values) grammar."""
    args = _arguments(slots)
    if slots[0] == "affine":
        return programs.reference(*args, "n")
    return filters._source(*args)


def _checks(slots):
    args = _arguments(slots)
    oracle = programs.oracle if slots[0] == "affine" else filters._oracle
    return [([list(xs)], oracle(*args, xs)) for xs in _INPUTS]


def _labels(dev):
    if not dev:
        for scale, offset, mode in affine._specs(False):
            action = "add" if offset > 0 else "subtract"
            yield "affine", str(scale), action, str(abs(offset)), mode
    for k, transform, mode in product(_NUMBERS, _MAP, programs.MODES):
        if (k == "9" and transform in _WITHHELD) != dev:
            continue
        for action in ("include", "exclude"):
            if (int(k), action == "include") != filters._HELD:
                yield "filter", k, action, transform, mode


def _linear(scale, offset, mode):
    """Vary the direction of the shift without changing the sentence frame."""
    yield from filters._letters(scale, offset, mode)
    # Include simple prose and formula requests with and without number words.
    for i, prompt in enumerate(affine._descriptions(scale, offset, mode)):
        if i in (0, 1, 2, 3, 5, 7, 8, 10):
            yield prompt
    amount = abs(offset)
    goal, _, target, order, _ = affine._OUTPUTS[mode]
    verb, prep, direction, sign = (("add", "to", "up", "+") if offset > 0
                                   else ("subtract", "from", "down", "-"))
    yield (f"Please help me convert a list of integer measurements in Python. "
           f"Multiply each by {scale} and adjust each product {direction} by {amount}. "
           f"I need {goal}. Can you send only process(values)?")
    yield (f"Python function process(values)\nInteger input list\nFor each n use {scale} * n {sign} {amount}.\n"
           f"Return {target}. Code only.")
    yield (f"Hi, I'm processing some integer readings. For every reading, please {verb} {amount} "
           f"{prep} {scale} times that reading. Can you return {target}? "
           "Send only the Python function process(values).")
    yield (f"Implement process(values) for a list of integers in Python. Multiply by {scale}, "
           f"then {verb} {amount} {prep} each product. Return the results as follows: {order}. "
           "Only send the function.")


def _filtered(k, keep, expr, mode):
    yield from filters._prompts(k, keep, expr, mode)
    verb, item = filters._MAPS[expr]
    goal, action, target = filters._RESULTS[mode]
    accept, ignore = ("include", "reject") if keep else ("exclude", "accept")
    rule = "a multiple" if keep else "not a multiple"
    polarity = "exactly divisible" if keep else "not exactly divisible"
    selection = "keep" if keep else "ignore"
    condition = "==" if keep else "!="
    yield (f"Implement process(values) in Python. Its input is a list of integers. "
           f"{accept.capitalize()} all entries divisible by {k}. For the selected entries, {verb}. "
           f"Return {goal}. Only provide the code.")
    yield (f"Hello,\nWould you send me process(values) in Python? I need {target}. "
           f"Please {selection} the multiples of {k} in my integer list. For every number "
           f"that qualifies use {item}. Just the code would be great.")
    yield (f"Function process(values) in Python. Given a list of integers, {ignore} "
           f"every integer that is not divisible by {k}. For each accepted entry, use {item}. "
           f"{action} Return the result. Code only.")
    yield (f"Hi, could you write a Python function for me? It's called process(values). "
           f"From my list of integers take only those that are {polarity} by {k}. "
           f"For each of these, {verb}. Return {goal}. Please send just the function.")
    yield (f"Python task: process(values) takes an integer list. Choose all n with n % {k} {condition} 0. "
           f"Compute {expr} for each chosen n. Return {target}. Source only.")
    yield (f"Could you do the following in Python? Work through an integer list and decide if "
           f"the current number is {rule} of {k}. If so, use {item}. Otherwise skip it. "
           f"I need {goal}. Reply with only process(values).")
    yield (f"Write only a Python definition of process(values) that produces {target}. "
           f"Start with a list of integers. First {selection} all multiples of {affine._WORDS[k]}. "
           f"Within the selected group, {verb}.")
    yield (f"Hi,\nFor a list of integers, can you {accept} all multiples of {k}? "
           f"On the numbers you keep, please {verb}. {action} "
           "Return the result. Reply only with Python source for process(values).")


def examples():
    result = []
    for slots in _labels(False):
        describe = _linear if slots[0] == "affine" else _filtered
        result.extend((prompt, slots) for prompt in describe(*_arguments(slots)))
    return result


def _development(k, keep, expr, mode):
    """New phrasing for a joint holdout across both polarities and all outputs."""
    test = "retain only" if keep else "remove"
    condition = "divisible" if keep else "not divisible"
    verb, item = filters._MAPS[expr]
    result = {"forward": "a list preserving the input sequence",
              "reverse": "a list with the transformed results in reverse input order",
              "ascending": "a list sorted by transformed value, from low to high",
              "sum": "the sum of the transformed values, with zero for an empty selection"}[mode]
    return (f"Implement process(values) for integer lists in Python. First {test} all multiples of {k}. "
            f"Transform each selected number to {item}. The return value must be {result}. Code alone.",
            f"Hello, I need some list processing in Python. I'd like {result}. "
            f"Use just the integers {condition} by {k}. For that subset please {verb}. "
            "Can you reply with just the function process(values)?")


def development():
    return [tuple((q, slots) for q in _development(*_arguments(slots))) for slots in _labels(True)]


def development_cases():
    cases = []
    for pair in development():
        for style, (prompt, slots) in zip(("specification", "email"), pair, strict=True):
            cases.append(dict(id=f"nano36-dev-{len(cases):03d}", suite="code", prompt=prompt,
                              expected=render(slots), tests=filters._assertions(_checks(slots)), style=style))
    return cases


def verify():
    """Check the split, token boundaries and references before admitting a single prompt."""
    from evals.nano30_tasks import admissible
    from model.nano16.prepare import shape
    from model.nano20 import verify_code
    from model.nano21.prepare import Filter

    train = examples()
    pairs = development()
    dev = [row for pair in pairs for row in pair]
    labels, held = list(_labels(False)), list(_labels(True))
    if (len(labels) != 848 or len(held) != 24 or len(set(labels + held)) != 872
            or Counter(s for _, s in train) != {s: 16 for s in labels}
            or Counter(s for _, s in dev) != {s: 2 for s in held}
            or any(a != b for (_, a), (_, b) in pairs)):
        raise ValueError("Missing or misplaced coding contrasts")
    records = [(render(s), _checks(s)) for s in labels + held]
    if (len({text for text, _ in records}) != len(records)
            or len({repr(tests) for _, tests in records}) != len(records)
            or any(admissible(source) is None for source, _ in records)):
        raise ValueError("Indistinct or invalid programs")
    seen, tokenizer = set(), Tokenizer()
    for prompt, slots in train + dev:
        programs.check_text(tokenizer, prompt, render(slots))
        if normal(prompt) in seen:
            raise ValueError("Duplicate coding prompt")
        seen.add(normal(prompt))
    reserved = Filter({shape(q) for q, _ in dev})
    if any(reserved.matches(shape(q)) for q, _ in train):
        raise ValueError("Training and development share a prompt fragment")
    return verify_code.check(records)
