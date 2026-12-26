"""Choose a supported quantity, an exact expression result or a short source span."""
from dataclasses import dataclass
import re

from model.nano23.runtime import completion
from model.nano24 import preserved
from model.nano25 import reader
from model.nano26 import selector as literal
from . import arithmetic, features, semantics

_UNSAFE = re.compile(
    r"[={}<>\x60\[\]]|\b(?:translate|summari[sz]e|explain|rewrite|reverse|replace|list|sort|"
    r"program|algorithm|function|print|json|python|javascript|html|csv|format|schema|"
    r"why not|step by step|show (?:the|your)|in words|upper ?case|lower ?case|"
    r"ignore (?:all|the|prior|previous)|instructions?|two answers|yes or no|"
    r"include (?:units|the units)|round (?:up|down|to)|percentage|ratio|decimal)\b", re.I)
_NUMERIC = re.compile(r"\b(?:how (?:many|much|long|far|old)|number|count|amount|total|"
                      r"quantity|difference|calculate|compute|digits?|integer)\b", re.I)
_FORMAT = re.compile(r"^(?:only|just|(?:please )?(?:respond|reply|return|give|write|answer|"
                     r"output|use|provide|state|report|enter|submit|copy|read)\b.*"
                     r"(?:digit|number|integer|answer|only|just|numeric|passage|following))", re.I)


@dataclass(frozen=True)
class Offer:
    text: str
    answer: str
    kind: str
    margin: float
    facts: tuple = ()


def numeric_parts(text):
    if not _NUMERIC.search(text) or semantics.ambiguous(text) or not arithmetic.numbers(text):
        return
    parts = [s.strip() for s in re.split(r"\n+|(?<=[.!?])\s+|\s*\|\s*", reader._LABEL.sub("\n", text))
             if s.strip()]
    questions = [s for s in parts if s.endswith("?")]
    if len(questions) != 1 or re.search(r"\d", questions[0]):
        return
    q = questions[0]
    if not semantics.quantity_request(q,text):
        return
    source = " ".join(s for s in parts if s != q and not _FORMAT.search(s))
    facts = arithmetic.numbers(source)
    if (facts and len(facts) == len(set(facts)) and facts == arithmetic.numbers(text)
            and 4 <= len(source.split()) <= 120 and len(q.split()) <= 40
            and "unknown" not in text.lower() and not re.search(r"\b(?:who|where|when|why)\b",q,re.I)):
        return source, q, facts


def rank(weights, options):
    scores = {}
    for value, x in options:
        score = sum(weights.get(k,0.) * v for k,v in x.items())
        scores[value] = max(scores.get(value, -float("inf")), score)
    if len(scores) < 2:
        return None
    top, runner = sorted(scores, key=scores.get, reverse=True)[:2]
    return top, scores[top]-scores[runner]


def predict(params, text):
    if (not isinstance(text, str) or len(text)>1536 or text.count("?")!=1
            or _UNSAFE.search(text) or semantics.COMPOUND.search(text) or len(text.split()) < 8):
        return
    numeric = numeric_parts(text)
    if numeric:
        source, query, facts = numeric
        desc = features.describe(source,query)
        intent = features.intent(desc)[1]
        prior = params.get("semantics",0)
        intent["prior"] = prior * semantics.intent(query,desc)
        compute, confidence = rank(params["intent"], enumerate([{},intent]))
        if compute:
            options = features.programs_for(facts, desc, params["extra"],with_program=True)
            result = rank(params["compute"], (
                (arithmetic.execute(facts,p),dict(x,prior=prior*semantics.operation(query,desc,p)))
                for p,x in options))
        else:
            result = rank(params["extract"], ((v,x) for v,(x,_) in zip(facts,desc[0],strict=True)))
        if result:
            value, margin = result
            return Offer(text,str(value),"compute" if compute else "extract",min(confidence,margin),facts)
    elif not re.search(r"\d", text):
        parts = reader._split(re.sub(r"(?i)(?:reply verbatim\.|for omitted details, return unknown\.)",
                                     "",text))
        if not parts or not literal._CUE.search(text):
            return
        source, question = parts
        query = question.split("?")[0]
        if len(query.split()) > 36:
            return
        result = rank(params["language"], [("unknown",{}), *features.spans(source,query)])
        if result:
            value, margin = result
            if ((value == "unknown" and literal._UNKNOWN.search(text))
                    or (value != "unknown" and value in source)):
                return Offer(text,value,"language",margin)


def propose(params, text):
    choice = predict(params, text)
    if choice and choice.margin >= params["margins"][choice.kind]:
        return choice


def apply(tok, before, proposal, limit, *, strict=False):
    previous, stop, used, route = before
    if (proposal is None or route != "fallback" or not stop or used >= limit
            or previous == proposal.answer or not previous.strip()):
        return before
    if preserved.protect(proposal.text, before):
        # A second precommitted policy refuses even out-of-range numerical corrections.
        number = previous.strip()
        if (strict or not proposal.facts or not re.fullmatch("[0-9]{1,7}",number)
                or int(number) in arithmetic.plausible(proposal.facts)):
            return before
    answer, stopped, cost, _ = completion(tok,proposal.answer,proposal.kind,limit-used)
    if stopped and answer == proposal.answer:
        return answer, True, used+cost, proposal.kind
    return before
