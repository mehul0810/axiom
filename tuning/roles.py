"""Bind model-selected operations to operands in reading order, within the plan grammar."""
import hashlib
from pathlib import Path
import re

from tuning import plans

PROFILE = "roles-v1"
SYSTEM = """Classify the operations in the question. Output only one command. Do not solve or repeat labels and numbers.
Time: clock followed by add or subtract for each shift in reading order.
Setup, concurrent work, cleanup: parallel
Ranking: highest or lowest for the requested first score.
Ordering: order followed by one word for EACH clue, in the exact sequence given. Use before if the left label precedes the right, after if it follows. Keep repeated directions. Do not reorder clues."""
_LABEL = re.compile(r"\b[A-Z]\b")
_NUMBER = re.compile(r"[0-9]+")
_TIME = re.compile(r"\b[0-9]{2}:[0-9]{2}\b")


def solve(question, plan):
    """Only emit an answer when a whole operation can be bound to the visible data."""
    if not isinstance(plan, str) or len(plan) > 128 or len(question) > 2048:
        return ""
    line = plan.strip()
    labels = _LABEL.findall(question)
    numbers = _NUMBER.findall(question)
    times = _TIME.findall(question)
    if re.fullmatch(r"clock(?: (?:add|subtract)){1,2}", line):
        shifts = line.split()[1:]
        if len(times) != 1 or times[0].split(":") != numbers[:2] or len(numbers) != len(shifts) + 2:
            return ""
        offsets = [("+" if word == "add" else "-") + n for word, n in zip(shifts, numbers[2:])]
        bound = " ".join(["clock", times[0], *offsets])
    elif times:
        return ""
    elif line == "parallel" and len(numbers) in (4, 5) and len(labels) < 2:
        bound = "join " + " ".join(numbers)
    elif line in ("highest", "lowest") and 4 <= len(labels) == len(numbers) <= 6:
        tokens = re.findall(r"\b[A-Z]\b|[0-9]+", question)
        if tokens[::2] != labels:
            return ""
        prefix = "high" if line == "highest" else "low"
        bound = " ".join([prefix, *(k + n for k, n in zip(labels, numbers))])
    elif re.fullmatch(r"order(?: (?:before|after)){3,5}", line) and not numbers:
        directions = line.split()[1:]
        if len(labels) != len(directions) * 2:
            return ""
        edges = [a + b if direction == "before" else b + a
                 for a, b, direction in zip(labels[::2], labels[1::2], directions)]
        bound = "order " + " ".join(edges)
    else:
        return ""
    return plans.solve(question, bound)


def protocol_digest():
    return hashlib.sha256(Path(__file__).read_bytes() + plans.protocol_digest().encode()).hexdigest()
