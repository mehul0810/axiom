"""New wording for the existing 24 functions. Only the instructions are held out here."""
from evals import nano32_code_cases as original
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import normal
from model.nano32 import coding

STYLES = ("specification", "email")


def _prompt(style, scale, offset, mode):
    amount = abs(offset)
    if style == "specification":
        adjustment = "plus" if offset > 0 else "minus"
        result = {
            "forward": "a list of final scores in order of increasing input position",
            "reverse": "a list of final scores in order of decreasing input position",
            "ascending": "a list of all final scores in nondecreasing numerical order",
            "sum": "the sum of all final scores, defined as zero for an empty input",
        }[mode]
        return ("Specification for process(values) in Python\n"
                "The argument is a list of integers. Each entry has a raw score and a final score.\n"
                f"The raw score is {scale} times the entry. The final score is the raw score "
                f"{adjustment} {amount}.\nThe function shall return {result}.\n"
                "Provide the function definition alone.")
    if style == "email":
        direction = "up" if offset > 0 else "down"
        result = {
            "forward": "a list of the adjusted readings in the order I sent them",
            "reverse": "a list of the adjusted readings going from the last input back to the first",
            "ascending": "a list of all the adjusted readings sorted from smallest to largest",
            "sum": "the total of the adjusted readings, or zero if I send an empty list",
        }[mode]
        return ("Subject: Adjusting my readings\n\nHi,\n"
                "I have a list of integer readings. Each reading should be multiplied "
                f"by {scale}. The product should then go {direction} by {amount}. "
                f"Can you make process(values) return {result}?\n\n"
                "Please send just the Python code. Thanks!")
    raise ValueError("Unknown confirmation style")


def references():
    return original.references()


def held():
    # Keep the executed controls byte-for-byte identical across wording changes.
    controls = original.held()[:24]
    specs = [(s, d, mode) for s, d in coding.RESERVED for mode in coding.MODES]
    rows, tokenizer = [], Tokenizer()
    for style in STYLES:
        for i, (control, spec) in enumerate(zip(controls, specs, strict=True), 1):
            prompt = _prompt(style, *spec)
            coding.check_text(tokenizer, prompt, control["expected"])
            rows.append(dict(control, id=f"nano32-confirm-{style}-{i:02d}", style=style, prompt=prompt))
    if len(rows) != 48 or len({normal(r["prompt"]) for r in rows}) != 48:
        raise ValueError("Incomplete confirmation instructions")
    return rows
