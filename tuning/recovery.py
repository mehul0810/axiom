"""Optional offline recovery of rejected role plans from explicit direction words."""
import hashlib
from pathlib import Path
import re

from tuning import roles

# Only absolute comparisons are supported. Decline exceptions and extra conditions.
_UNSUPPORTED = re.compile(
    r"\b(?:no|not|never|neither|nor|except|unless|without|ignore|omit|excluding|reverse|"
    r"reversed|but|instead|otherwise|possibly|sometimes|maybe|immediately|directly|adjacent|"
    r"between|either|or|if|last to first|latest to earliest|"
    r"back to front|right to left)\b", re.I)
_PAIR = re.compile(
    r"\b([A-Z])\s+(?:(?:(?:is|was|comes?|goes|stands?|sits?|runs?|arrives?|arrived|"
    r"finishes|finished|departed|performed|printed|speaks?|appears?|starts?|ends?|must come|"
    r"(?:is |was )?(?:placed|positioned|located|scheduled|listed|ranked))"
    r"\s+)?(before|after|ahead of|behind|earlier than|later than)"
    r"|(precedes|follows))\s+([A-Z])\b")
_FORWARD = {"before", "ahead of", "earlier than", "precedes"}
_RANK = re.compile(
    r"\b(highest|lowest|largest|smallest|greatest|least|most|fewest)(?: [a-z]+)? first\b"
    r"|\b(ascending|descending)\b"
    r"|\b(highest to lowest|lowest to highest|largest to smallest|smallest to largest)\b", re.I)


_FORMAT = re.compile(
    r"\b(?:without|no) (?:spaces|punctuation|separators|commas)"
    r"(?: (?:or|and) (?:spaces|punctuation|separators|commas))?\b", re.I)


def recover(question):
    """Read only the visible question. Never use a target, family, case ID or model score."""
    if len(question) > 2048:
        return ""
    text = _FORMAT.sub("", question)
    if _UNSUPPORTED.search(text) or re.search(r"n't\b", text, re.I):
        return ""
    if re.search(r"[0-9]", text):
        if re.search(r"[+−-]\s*[0-9]|[0-9][.,][0-9]", text):
            return ""
        matches = list(_RANK.finditer(text))
        if len(matches) != 1:
            return ""
        remainder = _RANK.sub("", text)
        if re.search(r"\b(highest|lowest|largest|smallest|greatest|least|most|fewest|front|last)\b", remainder, re.I):
            return ""
        direction = next(word for word in matches[0].groups() if word).lower()
        descending = direction in {"highest", "greatest", "most", "largest", "descending",
                                   "highest to lowest", "largest to smallest"}
        return roles.solve(question, "highest" if descending else "lowest")
    if re.search(r"\b(?:descending|ascending|backwards|backward|invert|reorder)\b", text, re.I):
        return ""
    directions = []
    for match in _PAIR.finditer(text):
        relation = match[2] or match[3]
        directions.append("before" if relation in _FORWARD else "after")
    # The role binder checks that all labels are consumed, and the order is unique.
    return roles.solve(question, "order " + " ".join(directions))


def replay(cases, reports):
    """Keep the original exact scores. Only a rejected, complete reply permits recovery."""
    result = {"recovery_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for arm in ("base", "adapter"):
        families = {}
        for case, row in zip(cases, reports[arm]["cases"], strict=True):
            family = case.id.rsplit("_", 1)[0]
            counts = families.setdefault(family, dict(total=0, original=0, attempted=0, recovered=0, final=0))
            counts["total"] += 1
            if not row["answer"] and row["finish"] == "stop":
                answer = recover(case.prompt)
                counts["attempted"] += bool(answer)
                counts["recovered"] += answer == case.expected
            counts["original"] += row["status"] == "pass"
            counts["final"] = counts["original"] + counts["recovered"]
        totals = {k: sum(group[k] for group in families.values()) for k in next(iter(families.values()))}
        result[arm] = dict(**totals, families=families)
    return result
