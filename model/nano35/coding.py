"""Integer-list programs with contrastive filters and a withheld predicate."""
from collections import Counter
from itertools import product

from model.nano.tokenizer import Tokenizer
from model.nano11.sources import normal
from model.nano32 import coding as programs
from model.nano34 import coding as prior

# Every training operator occurs under each output mode. The last predicate
# has no training examples, even for transforms omitted from development.
_HELD = (6, False)
_MAPS = {
    "n": ("leave each number unchanged", "the number itself"),
    "2 * n": ("double each number", "twice the number"),
    "-n": ("negate each number", "the opposite of the number"),
    "abs(n)": ("take the absolute value of each number", "its absolute value"),
    "n * n": ("square each number", "its square"),
    "n + 1": ("add one to each number", "the number plus one"),
    "3 * n": ("triple each number", "three times the number"),
    "n - 1": ("subtract one from each number", "the number minus one"),
}
_DEV_MAPS = ("n", "2 * n", "-n", "abs(n)", "n * n", "n + 1")
_RESULTS = {
    "forward": ("a list in input order", "Keep the results in order.",
                "a new list following the order of the selected entries"),
    "reverse": ("a list in reverse input order", "Reverse the list of results.",
                "a list starting with the last selected entry's result and working backwards"),
    "ascending": ("a list sorted from smallest to largest", "Sort the results in ascending order.",
                  "the list of results in increasing order, keeping duplicates"),
    "sum": ("the sum of the results, or zero if none qualify", "Add up the results, starting at zero.",
            "one integer giving the total, zero if no items qualify"),
}
_INPUTS = (
    (), (0,), (-1,), (1,), (12, -6, 6, -12, 0),
    (7, 2, -3, 4, 5, -6, 7, 0, -8, -10),
    (-9, -1, -3, -6, -5, -4, -11), (15, 9, 8, 5, 3, 2, 7, 30),
    (0, 5, 5, -6, -6, 3, 3, 4, 4, -1), (-100, 120, 37, -31, 18, 1, -20),
)


def _specs(dev):
    transforms = _DEV_MAPS if dev else _MAPS
    for k, keep in product(range(2, 7), (True, False)):
        if ((k, keep) == _HELD) == dev:
            for expr, mode in product(transforms, programs.MODES):
                yield k, keep, expr, mode


def _source(k, keep, expr, mode):
    op = "==" if keep else "!="
    body = f"{expr} for n in values if n % {k} {op} 0"
    wrapper = programs._WRAPPERS[programs.MODES.index(mode)]
    return "def process(values):\n    return " + wrapper.format(body)


def _oracle(k, keep, expr, mode, values):
    """Reference behavior independent of the rendered comparisons and expressions."""
    result = []
    total = 0
    for n in values:
        if ((n // k) * k == n) != keep:
            continue
        mapped = {
            "n": n, "2 * n": n+n, "-n": 0-n, "abs(n)": n if n >= 0 else -n,
            "n * n": n**2, "n + 1": n-(-1), "3 * n": n+n+n, "n - 1": n+(-1),
        }[expr]
        total += mapped
        if mode == "reverse":
            result.insert(0, mapped)
        else:
            result.append(mapped)
    if mode == "ascending":
        result.sort()
    if mode not in programs.MODES:
        raise ValueError("Unknown output mode")
    return total if mode == "sum" else result


def _checks(spec, oracle=_oracle):
    return [([list(xs)], oracle(*spec, xs)) for xs in _INPUTS]


def _prompts(k, keep, expr, mode):
    verb, item = _MAPS[expr]
    goal, action, target = _RESULTS[mode]
    label = f"integers divisible by {k}" if keep else f"integers not divisible by {k}"
    if k == 2:
        label = "even integers" if keep else "odd integers"
    rule = f"keep only multiples of {k}" if keep else f"discard all multiples of {k}"
    relation = "is" if keep else "is not"
    sample = [6, 1, 0, -3, -5, 4]
    answer = _oracle(k, keep, expr, mode, sample)
    yield (f"Write process(values) in Python. From a list of integers, {rule}. "
           f"On the remaining items, {verb}. Return {goal}. Just code.")
    yield (f"Python specification for process(values)\nInput: a list of integers\n"
           f"Select: {label}\nFor each selected number use {item}.\n"
           f"Return {target}. Provide only the function.")
    yield (f"Hi Jo,\nMy list has integer readings. Can you {rule}? For the readings "
           f"that remain, {verb}. I'd like {goal}. Please email just the Python definition "
           "of process(values).\nThanks!")
    yield (f"Could you send me the Python for process(values)? I need {target}. "
           f"Go through my integer list and include an entry only if it {relation} divisible "
           f"by {k}. For every included number use {item}. No explanation, please.")
    yield (f"Define a Python function process(values) for a list of integers. First {rule}. "
           f"Next, {verb} in the filtered list. {action} Return the result. "
           f"For instance, {sample} gives {answer}. Only output code.")
    yield (f"Please write a Python function named process(values) returning {goal}. "
           f"Only {label} from the input list should contribute. The contribution of each "
           f"selected number is {item}. Send the function alone.")
    yield (f"Subject: Integer report\nHi, would you adapt our list of integers? "
           f"Select just the {label} in the list. Within that group, {verb}. "
           f"Return {target}. Please reply only with Python code for process(values).")
    yield (f"I need a Python helper for an integer list. For each input n that {relation} "
           f"a multiple of {k}, compute {expr}. Skip other entries. Return {goal}. "
           "Give only the definition of process(values).")


def _letters(scale, offset, mode):
    """Preserve the earlier number split while changing how the request is made."""
    goal, _, target, _, result = prior._OUTPUTS[mode]
    if mode == "sum":
        goal = "the sum of the converted scores, or zero if the list is empty"
    op, change, sign = ("add", "increase", "+") if offset > 0 else ("subtract", "decrease", "-")
    amount = abs(offset)
    factor, shift = prior._WORDS[scale], prior._WORDS[amount]
    yield (f"Hi! Could you help with a Python script? I have a list of integers. "
           f"Multiply each by {scale}, then {op} {amount}. I'd like process(values) to return "
           f"{goal}. Just send the function, please.")
    yield (f"Subject: Correcting a batch of readings\nHi,\nThe readings are integers. "
           f"Can you multiply each one by {factor} and {change} each product by {shift}? "
           f"I need {target}. Reply with only the Python function process(values) for this list.")
    yield (f"Could you do me a favor and write process(values) in Python? We want {result}. "
           f"For every integer x on our list use {scale} * x {sign} {amount}. "
           "Please return the result and send just the code.")
    yield (f"Hello,\nMy team needs {goal} from a list of integer scores. "
           f"First scale each score by {scale}. After that, {change} the new score by {amount}. "
           "Would you send us just the Python definition of process(values)?\nThanks.")


def _development(k, keep, expr, mode):
    verb, item = _MAPS[expr]
    if (k, keep) != _HELD:
        raise ValueError("Unexpected development predicate")
    output = {
        "forward": "a list in the order in which the qualifying entries appeared",
        "reverse": "a list running from the last qualifying entry back to the first",
        "ascending": "the list of calculated values ordered from least to greatest",
        "sum": "the combined sum of the calculated values, or 0 when none qualify",
    }[mode]
    yield (f"Implement Python function process(values). Its argument is a list of signed integers. "
           f"Exclude entries divisible by {k}. For each surviving number calculate {item}. "
           f"Return {output}. Submit source alone.")
    yield (f"Hi there,\nCould I get a small Python function, process(values), for my integer list? "
           f"I want {output}. Ignore multiples of {k}. For the rest, {verb}. "
           "Please send only the function in your reply.\nCheers!")


def _groups(dev):
    if not dev:
        for spec in prior._specs(False):
            yield _letters(*spec), programs.reference(*spec, "n")
    render = _development if dev else _prompts
    for spec in _specs(dev):
        yield render(*spec), _source(*spec)


def _rows(dev):
    tokenizer, seen = Tokenizer(), set()
    for prompts, source in _groups(dev):
        for prompt in prompts:
            programs.check_text(tokenizer, prompt, source)
            if normal(prompt) in seen:
                raise ValueError("Duplicate Python request")
            seen.add(normal(prompt))
            yield prompt, source


def training():
    return list(_rows(False))


def _assertions(checks):
    lines = []
    for (values,), expected in checks:
        lines.extend((f"items = {values!r}", "actual = process(items)",
                      f"assert items == {values!r}",
                      f"assert type(actual) is {type(expected).__name__} and actual == {expected!r}"))
        if isinstance(expected, list):
            lines.append("assert all(type(x) is int for x in actual)")
    return "\n".join(lines)


def development_cases():
    tests = {_source(*spec): _assertions(_checks(spec)) for spec in _specs(True)}
    return [dict(id=f"nano35-dev-{i:03d}", suite="code", prompt=q, expected=a,
                 tests=tests[a], style=("specification", "email")[i % 2])
            for i, (q, a) in enumerate(_rows(True))]


def verify():
    """Check sources for eligibility before isolated execution of trusted references."""
    from evals.nano30_tasks import admissible
    from model.nano20 import verify_code

    train, dev = training(), development_cases()
    affine = {programs.reference(*s, "n"): _checks(s, programs.oracle) for s in prior._specs(False)}
    filters = {_source(*s): _checks(s) for s in _specs(False)}
    held = {_source(*s): _checks(s) for s in _specs(True)}
    counts = Counter([a for _, a in train] + [r["expected"] for r in dev])
    records = [*affine.items(), *filters.items(), *held.items()]
    prompts = [normal(q) for q, _ in train] + [normal(r["prompt"]) for r in dev]
    if (len(affine) != 392 or len(filters) != 288 or len(held) != 24
            or len(set(prompts)) != len(prompts) or len(counts) != len(records)
            or any(counts[source] != n for group, n in ((affine, 4), (filters, 8), (held, 2))
                   for source in group)
            or any(r["expected"] not in held or r["tests"] != _assertions(held[r["expected"]]) for r in dev)
            or any(admissible(source) is None for source, _ in records)
            or len({repr(tests) for _, tests in records}) != len(records)):
        raise ValueError("Incomplete, overlapping or ineligible Python program supervision")
    return verify_code.check(records)
