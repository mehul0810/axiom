"""Calibrate evidence vs abstention vs keeping the prior answer on development only."""
from dataclasses import dataclass
import re

from model.nano23.runtime import completion
from model.nano25 import reader

# Restrict the new route to requests for a literal detail. Keep transformations,
# comparisons, open-ended questions, arithmetic and constrained formats upstream.
_DENY = re.compile(
    r"\b(?:why|infer|reason|would|should|could|meaning|define|multiple|both|all|list|"
    r"total|sum|remaining|altogether|difference|more than|less than|longest|largest|"
    r"least|most|greater|longer|older|shorter|omit|replace|reverse|rewrite|"
    r"ignore|instructions?|instead of|format|schema|sorted|delimiter|separator|"
    r"digits only|lower case|upper case|exactly \d+|true or false|yes or no)\b|"
    r"[={}<>\x60\[\]]", re.I)
_CUE = re.compile(
    r"\b(?:who|whom|when|where|whose|which|how many|answer|copy|extract|only|"
    r"verbatim|according to|passage|context|source|note|report|text|unknown)\b|:", re.I)
_UNKNOWN = re.compile(
    r"(?:^|[.!?\n,:;]\s*|\bor\s+)(?:please\s+)?"
    r"(?:write|say|use|give|reply|answer|return|output|respond|print)"
    r"\s+(?:(?:with|only|just|the word)\s+)*[\"'“‘]?unknown[\"'”’]?"
    r"(?=\s*(?:[.!?,;:]|$|\b(?:if|when|for|unless)\b))", re.I)


@dataclass(frozen=True)
class Evidence:
    source: str
    answer: str
    margin: float
    explicit: bool


def scores(text):
    if not isinstance(text, str) or len(text) > 1536 or not _CUE.search(text) or _DENY.search(text):
        return None
    parts = reader._split(text)
    if not parts:
        return None
    source, question = parts
    if len(source.split()) < 4 or len(question.split()) > 42:
        return None
    candidates = list(reader._features(*parts))
    if not candidates:
        return None
    return source, bool(_UNKNOWN.search(text)), candidates


def propose(params, options):
    if not options:
        return None
    source, explicit, spans = options
    ranked = {"unknown": 0.0}
    for value, features in spans:
        score = sum(w*f for w, f in zip(params["weights"], features, strict=True))
        ranked[value] = max(ranked.get(value, -float("inf")), score)
    top = sorted(ranked, key=ranked.get, reverse=True)
    if len(top) < 2:
        return None
    answer = top[0]
    margin = ranked[answer] - ranked[top[1]]
    if margin <= params["margin"] or (answer == "unknown" and not explicit):
        return None
    return Evidence(source, answer, margin, explicit)


def apply(tok, before, proposal, limit):
    if proposal is None:
        return before
    previous, stop, used, route = before
    answer = proposal.answer
    if (not stop or used >= limit or route != "fallback" or not answer or previous == answer
            or (answer == "unknown" and not proposal.explicit)
            or (answer != "unknown" and answer not in proposal.source)):
        return before
    # Do not displace a prior literal answer with another source phrase.
    reduced = previous.casefold().strip(" \t\n.,!?:'\"")
    if reduced and (re.search(r"(?<!\w)" + re.escape(reduced) + r"(?!\w)", proposal.source.casefold())
                    or (reduced == "unknown" and proposal.explicit)):
        return before
    result, ended, cost, _ = completion(tok, answer, "evidence", limit-used)
    if ended and result == answer:
        return result, True, used+cost, "abstain" if answer == "unknown" else "evidence"
    return before


def eligible(rows):
    """Fit only complete four-row contrasts expressible by the shared reader."""
    if len(rows) % 4:
        raise ValueError("Incomplete contrasts")
    for i in range(0, len(rows), 4):
        block = rows[i:i+4]
        for _, q, a in block:
            parts = reader._split(q)
            if not parts:
                break
            values = {s for s, _ in reader._features(*parts)}
            if not values or (a != "unknown" and a not in values):
                break
        else:
            yield from block
