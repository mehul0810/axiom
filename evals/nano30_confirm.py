"""Post-hoc robustness checks on first submissions. Never used for model selection."""
from collections import Counter
import json
from pathlib import Path
from random import Random
import re

from evals import nano30_tasks as tasks
from evals.nano12_controls import save
from model.nano11.sources import digest

REPORT = Path(__file__).with_suffix(".json")


def lists():
    rng = Random(3077)
    cases = [list(range(-37, 38)), [0]*11, [21,-21]*4, [97,97,-100,41,-3]]
    while len(cases) < 64:
        values = [rng.randrange(-100, 101) for _ in range(rng.randint(4, 32))]
        if values not in cases:
            cases.append(values)
    return cases


def oracle(prompt, values):
    """Derive the six withheld combinations directly from their English instructions."""
    if "are positive. For each, add one." in prompt:
        out = [n+1 for n in values if n > 0]
    elif "are negative. For each, subtract two." in prompt:
        out = [n-2 for n in values if n < 0]
    elif "are even. For each, double it." in prompt:
        out = [2*n for n in values if n % 2 == 0]
    elif "are odd. For each, triple it." in prompt:
        out = [3*n for n in values if n % 2]
    elif "are nonzero. For each, square it." in prompt:
        out = [n*n for n in values if n != 0]
    elif "are divisible by three. For each, negate it." in prompt:
        out = [-n for n in values if n % 3 == 0]
    else:
        raise ValueError("Unknown composition")
    if "in reversed input order" in prompt:
        return out[::-1]
    if "in input order" in prompt:
        return out
    if "sorted in ascending order" in prompt:
        return sorted(out)
    if "the sum, or zero if empty" in prompt:
        return sum(out)
    raise ValueError("Unknown output rule")


def confirm():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    cases, answers = tasks.read()
    report = json.loads(tasks.REPORT.read_text())
    checked = json.loads(tasks.public_worker.verified(tasks.VERDICTS, report["verdicts"]))["decisions"]
    inputs = lists()
    programs = []
    for item in cases:
        if item["suite"] == "code":
            tests = []
            for seq in inputs:
                expected = oracle(item["prompt"],seq)
                tests.append(f"result = process({seq!r})\n"
                             f"assert type(result) is {type(expected).__name__} and result == {expected!r}")
            programs.append(dict(item, tests="\n".join(tests)))
        else:
            programs.append(item)
    replay = tasks.grade_code(programs, answers)
    result = {}
    for key, group in answers.items():
        new, old = replay["decisions"][key], checked[key]
        math = [r for c,r in zip(cases, group, strict=True) if tasks.subset(c) == "arithmetic"]
        result[key] = dict(code=dict(Counter(new.values())), changed=sum(new[k]!=v for k,v in old.items()),
                           per_composition=[sum(new[c["id"]]=="passed" for c in cases[i:i+4])
                                            for i in range(0,24,4)],
                           integers=sum(bool(re.fullmatch(r"-?\d+",r["answer"].strip())) for r in math),
                           capped=sum(not r["stopped"] for r in math))
    record = dict(source=digest(Path(__file__)), primary=digest(tasks.REPORT), inputs=len(inputs),
                  controls=replay["positive_controls"], results=result)
    save(REPORT, record)
    print(result)


if __name__ == "__main__":
    confirm()
