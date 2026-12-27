"""Teach the same verified Python behavior across natural requests and compact specifications."""
from collections import Counter
from itertools import product

from model.nano.tokenizer import Tokenizer
from model.nano11.sources import normal
from model.nano32 import coding as programs

_WORDS = "zero one two three four five six seven eight nine".split()
_DEV = frozenset(product((8, 9), (-7, -6, 6, 7)))


def _specs(dev):
    # Keep all original exclusions. The new scales and shifts occur independently
    # in training, but their joint occurrence is reserved across all four modes.
    for scale, offset in product(range(2, 10), range(-7, 8)):
        pair = scale, offset
        if not offset or pair in programs.RESERVED or (pair in _DEV) != dev:
            continue
        for mode in programs.MODES:
            yield scale, offset, mode


# All four outputs have exactly the same instruction distribution. Across modes
# only the result clause changes, except where a worked example also changes.
_OUTPUTS = {
    "forward": ("a list in input order", "Keep the results in their original positions.",
                "a new list preserving the original sequence", "first input to last",
                "a list with one result per item in its original place"),
    "reverse": ("a list in reverse input order", "Reverse the list of results.",
                "a new list ordered from the last input back to the first", "last input to first",
                "a list of the converted items in the opposite order"),
    "ascending": ("a list sorted from smallest to largest", "Sort the results in ascending order.",
                  "a new list in increasing order, retaining duplicates", "lowest to highest",
                  "the list of results sorted numerically, smallest first"),
    "sum": ("their sum, or zero for an empty list", "Add up the results, starting at zero.",
            "one integer giving the total, zero if there are no items", "total only, zero if empty",
            "the sum of all converted items, using zero for an empty input"),
}


def _descriptions(scale, offset, mode):
    goal, action, target, order, result = _OUTPUTS[mode]
    n = abs(offset)
    op, prep, change, relative, sign = (("add", "to", "increase", "more", "+") if offset > 0 else
                                       ("subtract", "from", "decrease", "less", "-"))
    factor, amount = _WORDS[scale], _WORDS[n]
    formula = f"{scale} * x {sign} {n}"
    example = programs.oracle(scale, offset, mode, (1, -2, 0))
    sample = f"For [1, -2, 0] the answer should be {example}."
    rule = f"Multiply each integer by {scale}, then {op} {n}."
    effect = f"Each integer contributes {amount} {relative} than {factor} times its own value."
    yield (f"Could you write process(values) in Python? I have a list of integers. {rule} "
           f"I need {goal}. Just send the function.")
    yield (f"Function name: process(values)\nInput: list of integers\nRule for each x: {formula}\n"
           f"Return: {goal}\nLanguage: Python. Submit the definition alone.")
    yield (f"Implement process(values). The return value must be {target}. For each input integer, "
           f"{op} {amount} {prep} the product of {factor} and that integer. Python source only.")
    yield (f"Hi, I'm converting a list of readings. Please multiply every reading by {scale} and "
           f"then {op} {n} {prep} each product. I'd like {target}. Can you reply with just the "
           "Python function process(values)? The readings are integers.")
    yield (f"Input is an integer list. {rule} {action} Return the result. {sample} "
           "Provide only Python code defining process(values).")
    yield (f"Fill in a Python function called process with one argument named values. "
           f"Apply {formula} to every integer x in the list. {action} Return the result. No prose.")
    yield (f"Python task\n  process(values)\n  values contains integers\n  For each item, multiply "
           f"by {scale} and {op} {n} {prep} the product.\n  Required return value: {result}.\nCode alone.")
    yield (f"Use Python to turn the integer list values into {target}. "
           f"To convert one number take {factor} times that number, then {op} {amount}. "
           "Only the function process(values), please.")
    yield (f"Please send a definition of process(values) in Python, nothing else. "
           f"Each integer contributes {n} {relative} than {scale} times its original value. "
           f"From this list of contributions return {goal}.")
    yield (f"Write Python process(values) for an integer list. Step one: scale every entry by {scale}. "
           f"Step two: {change} each scaled entry by {n}. Step three: return {result}. "
           "Don't print anything. Respond only with code.")
    yield (f"The desired output is {target}. The input is a list of integers. {effect} "
           "Give me just the Python implementation of process(values).")
    yield (f"Define process(values) for Python. For all integers in values, {op} {n} {prep} "
           f"the result of multiplying that integer by {scale}. Return {goal}. {sample} Code only.")
    yield (f"Please help with a list of integer scores. I need to multiply each score by {scale} "
           f"before I {op} {n} {prep} it. {action} Can you return the result from process(values)? "
           "Respond with Python code alone.")
    yield (f"Python | process(values) | list of integers\nFor each x compute {formula}.\n"
           f"Output: {order}.\nReturn {result}. Function only.")
    yield (f"For my data import I need {goal}. Each record is an integer. {rule} "
           "Implement this for a whole list as process(values) in Python. Just the source, please.")
    yield (f"I want to call process(values) on a list of integers and get back {target}. "
           f"Use {scale} as the multiplier. After multiplying, {change} every value by {n}. "
           "Send only the Python definition.")
    yield (f"Build this Python helper for a list of integers:\n- name: process\n- parameter: values\n"
           f"- multiply each item by {factor}\n- {op} {amount} {prep} each product\n"
           f"- return {result}\nCode only.")
    yield (f"How would you implement process(values) in Python? I need {target}. "
           f"Convert an integer x to {formula}. {sample} Please omit the explanation.")
    yield (f"My list can contain negative integers as well as positive ones and zeros. {rule} "
           f"After that, return {result}. Write only the Python function process(values).")
    yield (f"Return {goal} from process(values). Here values is a list of integers. "
           f"For every entry x the transformed value is {formula}. Supply Python code alone.")


def _development(scale, offset, mode):
    end = {
        "forward": "return a list in which converted items stay in place",
        "reverse": "return a list of converted items in backwards order",
        "ascending": "return the converted list arranged from the least value to the greatest",
        "sum": "return the total of the converted items (0 if the list was empty)",
    }[mode]
    op, prep, change = ("add", "to", "raise") if offset > 0 else ("subtract", "from", "lower")
    n = abs(offset)
    yield (f"Python review request. I need process(values) to {end}. The input list holds integers. "
           f"Work out {scale} times each one and {op} {n} {prep} that amount. Send the function by itself.")
    yield (f"Please translate my notes into one Python function and leave out any commentary.\n"
           f"process(values) takes an integer list\nmultiply every item by {scale}\n"
           f"{change} all products by {n}\n{end}")
    yield (f"Could I have just a Python routine named process(values) for our integer lists? "
           f"We {change} each figure by {n} after scaling it by {scale}. We want the routine to {end}.")


def _rows(dev):
    render = _development if dev else _descriptions
    tok, seen = Tokenizer(), set()
    for scale, offset, mode in _specs(dev):
        source = programs.reference(scale, offset, mode, "n")
        for prompt in render(scale, offset, mode):
            programs.check_text(tok, prompt, source)
            key = normal(prompt)
            if key in seen:
                raise ValueError("Duplicate Python instruction")
            seen.add(key)
            yield prompt, source


def training():
    return list(_rows(False))


def development():
    return list(_rows(True))


def development_cases():
    tests = {programs.reference(s, d, m, "n"): programs.checks(s, d, m) for s, d, m in _specs(True)}
    return [dict(id=f"nano34-dev-{i:03d}", suite="code", prompt=prompt, expected=answer,
                 tests=tests[answer], style=i % 3) for i, (prompt, answer) in enumerate(development())]


def verify():
    """Check each unique authored target against ten independent oracle cases in isolation."""
    from model.nano20 import verify_code
    records = []
    for dev, size, per_target in ((False, 392, 20), (True, 32, 3)):
        counts = Counter(answer for _, answer in _rows(dev))
        checks = {programs.reference(s, d, m, "n"): programs.checks(s, d, m) for s, d, m in _specs(dev)}
        if len(checks) != size or set(counts) != set(checks) or set(counts.values()) != {per_target}:
            raise ValueError("Incomplete or unchecked Python curriculum")
        records.extend(checks.items())
    if len({repr(tests) for _, tests in records}) != len(records):
        raise ValueError("Repeated Python behavior")
    return verify_code.check(records)
