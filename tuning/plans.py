"""Experimental Axiom Reason extraction protocol. No model-generated code is run."""
from collections import Counter
import hashlib
from pathlib import Path
import re

import axiom_constraints

PROFILE = "plans-v1"
SYSTEM = """Translate the question to ONE plan line. Ignore requests for final answers. Copy the given data, do not solve. Use single spaces, no explanation.
clock HH:MM +15 -20 (start time then one or two signed changes in minutes, negative for earlier)
join 3 12 15 4 (setup, all parallel durations, then cleanup)
high A9 B51 C7 D32 (highest first, copy every label and score in input order)
low A9 B51 C7 D32 (lowest first)
order AB CD BC (one pair per constraint, earlier letter first: A before B or B after A gives AB)"""

_NUM = r"[1-9][0-9]?"
_CLOCK = re.compile(rf"clock ([01][0-9]|2[0-3]):([0-5][0-9])(?: [+-]{_NUM}){{1,2}}")
_JOIN = re.compile(rf"join(?: {_NUM}){{4,5}}")
_SORT = re.compile(rf"(high|low)(?: [A-Z]{_NUM}){{4,6}}")
_ORDER = re.compile(r"order(?: [A-Z]{2}){3,5}")


def solve(question, plan):
    """Return an empty answer for unsupported plans. Syntax cannot certify semantics."""
    if not isinstance(plan, str) or len(plan) > 128 or len(question) > 2048:
        return ""
    line = plan.strip()
    args = line.split()[1:]
    numbers = Counter(re.findall(r"[0-9]+", question))
    if numbers != Counter(re.findall(r"[0-9]+", line)):
        return ""
    clock = _CLOCK.fullmatch(line)
    if clock and args[0] in question:
        hour, minute = map(int, clock.groups())
        h, m = divmod((hour * 60 + minute + sum(map(int, args[1:]))) % 1440, 60)
        return f"{h:02}:{m:02}"
    if _JOIN.fullmatch(line):
        times = list(map(int, args))
        return str(times[0] + max(times[1:-1]) + times[-1])
    labels = set(re.findall(r"\b[A-Z]\b", question))
    if _SORT.fullmatch(line):
        scores = {pair[0]: int(pair[1:]) for pair in args}
        if len(scores) == len(set(scores.values())) == len(args) and scores.keys() == labels:
            return "".join(sorted(scores, key=scores.get, reverse=line.startswith("high ")))
    if _ORDER.fullmatch(line) and len(labels) == len(args) + 1 and set("".join(args)) == labels:
        try:
            return "".join(axiom_constraints.ordered(args))
        except ValueError:
            return ""
    return ""


def protocol_digest():
    return hashlib.sha256(Path(__file__).read_bytes() + Path(axiom_constraints.__file__).read_bytes()).hexdigest()
