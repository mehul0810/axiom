"""Inspect the structure of saved answers after grading. Never execute or repair them."""
import ast
from collections import Counter
import re

from evals import nano38_history as history
from evals.nano35_report import load
from evals.nano37_trace import form


def defines_function(answer):
    # Inspect the same final Python block as the public code grader.
    blocks = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", answer, re.S | re.I)
    code = (blocks[-1] if blocks else answer).strip()
    if len(code) > 32768:
        return False
    try:
        return any(isinstance(n, ast.FunctionDef) for n in ast.parse(code).body)
    except (SyntaxError, ValueError, RecursionError, UnicodeError):
        return False


def describe(source, cases):
    report = load(source.REPORT)
    pin = history.verified(source.PIN, report["first"])

    def saved(name):
        obj = history.verified(source.RUN / (name + ".json"), pin["runs"][name])
        if obj["identity"] != pin["identity"]:
            raise ValueError("Different response identity")
        return obj["run"]

    answers = saved("generation")["cases"][:143]
    exercises = saved("exercises")
    if (len(cases) != 143 or [v["id"] for v in cases] != [v["id"] for v in answers]
            or exercises["key"] != source.KEY or len(exercises["rows"]) != 192):
        raise ValueError("Unmatched public answers or exercises")
    definitions = Counter(row["suite"] for row, item in zip(cases, answers, strict=True)
                          if defines_function(item["answer"]))
    start = 48 * source.PACKETS.index("wording")
    familiar = Counter(form(row["answer"]) for row in exercises["rows"][start:start+48])
    return dict(definitions=dict(definitions), familiar=dict(familiar))


if __name__ == "__main__":
    groups, _ = history.prior.repeat.original.packets()
    cases = [row for name in history.refs.OLD.PUBLIC for row in groups[name]]
    for module in (history.archive, history):
        print(module.KEY, describe(module, cases))
