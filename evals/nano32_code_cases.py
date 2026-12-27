"""Two assessment-only ways to request the same 24 reserved Python functions."""
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import normal
from model.nano32 import coding

STYLES = ("contract", "request")


def _prompt(style, scale, offset, mode):
    i = coding.MODES.index(mode)
    magnitude = abs(offset)
    verb, side = ("add", "to") if offset > 0 else ("subtract", "from")
    if style == "contract":
        result = ("list in input order", "list in reversed input order",
                  "list sorted in ascending order", "sum of all outputs (zero if empty)")[i]
        return (f"Python function process(values)\nInput: list of integers\n"
                f"Per item: multiply by {scale}, then {verb} {magnitude}\n"
                f"Return: {result}\nSubmit only code.")
    if style == "request":
        goal = ("a list of converted numbers in input order",
                "a list of converted numbers in reverse input order",
                "a list of converted numbers from smallest to largest",
                "the sum of the converted numbers, or zero for an empty list")[i]
        return (f"Could you return {goal}? To convert the input, multiply each integer "
                f"in the list by {scale} and {verb} {magnitude} {side} each product. "
                "Please reply with just a Python function called process(values).")
    raise ValueError("Unknown writing style")


def references():
    return [(coding.reference(s, d, m, "item"), coding.checks(s, d, m))
            for s, d in coding.RESERVED for m in coding.MODES]


def held():
    rows, tokenizer = [], Tokenizer()
    specs = [(s, d, m) for s, d in coding.RESERVED for m in coding.MODES]
    programs = references()
    for style in STYLES:
        for i, (spec, (source, cases)) in enumerate(zip(specs, programs, strict=True), 1):
            prompt = _prompt(style, *spec)
            coding.check_text(tokenizer, prompt, source)
            tests = "\n".join(f"result = process({xs!r})\n"
                              f"assert type(result) is {type(y).__name__} and repr(result) == {repr(y)!r}"
                              for (xs,), y in cases)
            rows.append(dict(id=f"nano32-code-{style}-{i:02d}", suite="code", style=style,
                             prompt=prompt, expected=source, tests=tests))
    if len(rows) != 48 or len({normal(r["prompt"]) for r in rows}) != 48:
        raise ValueError("Incomplete assessment styles")
    return rows
