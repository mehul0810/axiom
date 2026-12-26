"""Scope checks and weak operation preferences, weighted on development only."""
import re

COMPOUND = re.compile(r"\b(?:and|or) (?:how|what|which|where|why|when|who)\b|"
                      r"\b(?:one|two|three|single|\d+) (?:words?|sentences?|lines?|characters?)\b",re.I)
_MIXED = re.compile(
    r"[.,]\d|\d\s*[-+*/^–—]|[+*/^]|"
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"[a-z]+teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|"
    r"thousand|million|dozen|double|twice|half|quarter|triple|convert|percent|"
    r"hundreds|thousands|millions|negative|at least|at most|approximately)\b",re.I)
_NUMERIC = re.compile(r"\b(?:digits?|integer|numeral|numeric|number only|"
                      r"only (?:the |a )?number|just (?:the |a )?number)\b",re.I)
_QUANTITY = re.compile(r"\b(?:how (?:many|much|far|old|long)|number|count|amount|"
                       r"quantity|total|difference|calculate|compute)\b",re.I)


def ambiguous(text):
    return bool(_MIXED.search(text) or any(not c.isascii() and c not in "“”‘’—–" for c in text))


def quantity_request(q,text):
    return (bool(_QUANTITY.search(q) or _NUMERIC.search(text))
            and bool(re.search(r"\b(?:how|what|which|calculate|compute)\b",q,re.I))
            and not re.search(r"\b(?:what|which) (?:colou?r|name|date|day|time|place|person)\b",q,re.I))


def intent(q,desc):
    choices, signals, _, _ = desc
    if signals.intersection({"q/union","q/difference","q/remaining","q/explicit","q/after"}):
        return 2.
    if "s/share" in signals and "q/rate" in signals:
        return 1.
    if "s/rate" in signals and "q/rate" not in signals:
        return .75
    return -.7 if max(x.get("unique",0.) for x,_ in choices)>.5 else 0.


def operation(q,desc,program):
    choices, signals, _, _ = desc
    operators = [s for s in program if type(s) is str]
    operands = [s for s in program if type(s) is int]
    union = "q/union" in signals
    divide = "q/rate" in signals and "s/share" in signals
    multiply = "s/rate" in signals and not divide
    difference = bool({"q/difference","q/remaining"} & signals)
    score = -.6*(len(operators)-1)
    if difference or ("loss" in signals and not union):
        score += 2.2 if "-" in operators else -1.
    elif "gain" in signals or union:
        score += 1.7 if "+" in operators else 0.
    if len(choices)==2:
        if difference:
            score += 2. if "-" in operators else 0.
        elif divide:
            score += 2. if "//" in operators else 0.
        elif multiply:
            score += 2. if "*" in operators else 0.
    if "//" in operators:
        score += 2. if divide else (-1. if "s/share" not in signals else 0.)
    if "*" in operators:
        score += 2. if multiply else -1.
    if "-" in operators and len(operands)==2:
        score += choices[operands[1]][0]["loss"] - choices[operands[0]][0]["loss"]
    if union and not multiply and not difference:
        score += 1. if all(o=="+" for o in operators) else -.5
    return score
