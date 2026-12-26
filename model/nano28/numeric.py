"""An independently trained numerical reader, limited to explicit number-only requests."""
from dataclasses import dataclass
import re

from model.nano23.runtime import completion
from model.nano27 import arithmetic, features, selector, semantics

_REQUEST = re.compile(
    r"(?:^|[.!?;:\n|])\s*(?:please\s+)?"
    r"(?:(?:give|answer|respond|return|reply|write|output|report|provide|use|enter|state)"
    r"\s+(?:with\s+)?(?:(?:the\s+)?(?:answer|result)\s+)?(?:(?:as|in)\s+)?)?"
    r"(?:(?:only|just)\s+(?:(?:a|an|the|single|whole|final|exact|requested|numeric)\s+){0,3}"
    r"(?:digits?|number|integer|numeral|value)(?: in digits)?|"
    r"(?:(?:a|an|the|one|single|whole|final)\s+){0,3}(?:digits?|numbers?|integers?|numerals?)"
    r"(?: only|, nothing else)|(?:a single|one) (?:integer|number|numeral))"
    r"(?:,? please)?\s*(?=[.!;\n|]|$)",re.I)
_EXCLUDE = re.compile(r"\b(?:unknown|missing|not enough|uncertain|word form|approximate|"
                      r"reason|reasoning|explanation|rationale|roman|with units|add units|justify|show work|"
                      r"negative|rounding|unit conversion|including units|digits? after|"
                      r"how many digits|leading zero|number of words|phone|serial|postcode|zip code)\b",re.I)
_CLAUSE = re.compile(r"[.;!?\n]|\b(?:and|while|but|whereas|then)\b",re.I)
_COMPARE = re.compile(r"\b(?:than|difference|exceed\w*|gap|how many (?:more|fewer|less))\b",re.I)


@dataclass(frozen=True)
class Proposal:
    value: str
    facts: tuple
    route: str


def parse(text):
    if (not isinstance(text,str) or not 12<=len(text)<=1536 or text.count("?")!=1
            or not _REQUEST.search(text) or _EXCLUDE.search(text) or selector._UNSAFE.search(text)
            or semantics.COMPOUND.search(text)):
        return
    # Ignore an instruction about the number of answers, never an operand in the story.
    text = re.sub(r"\bone (?=(?:integer|number|numeral)\b)","a single ",text,flags=re.I)
    return selector.numeric_parts(text)


def describe(source,question):
    """Add clause-level matching and cross-quantity role cues to the shared representation."""
    choices,signals,keys,common = features.describe(source,question)
    words = set(features.words(question))
    portions = []
    for match in arithmetic.NUM.finditer(source):
        left = _CLAUSE.split(source[:match.start()])[-1]
        right = _CLAUSE.split(source[match.end():])[0]
        portions.append(set(features.words(left+" "+right)))
    for i,(f,unit) in enumerate(choices):
        other = set().union(*(v for j,v in enumerate(portions) if j!=i))
        f.update(local=len(portions[i]&words),exclusive=len((portions[i]-other)&words),
                 shared_unit=bool(unit and unit[0] in other),unmatched=not portions[i]&words,
                 direct=bool(words and words.issubset(portions[i])))
    if _COMPARE.search(question):
        signals.add("contrast")
    if re.search(r"\b(?:together|combined|altogether|sum|in total|in all|total)\b",question,re.I):
        signals.add("combine")
    if re.search(r"\b(?:left|remaining|remain|still|rest|unused)\b",question,re.I):
        signals.add("balance")
    if re.search(r"\b(?:split|share\w*|equal\w*|evenly|divid\w*)\b",source,re.I):
        signals.add("split")
    return choices,signals,keys,common


def options(facts,desc,extra):
    for program,x in features.programs_for(facts,desc,extra,with_program=True):
        indices = [v for v in program if type(v) is int]
        ops = [v for v in program if isinstance(v,str)]
        x["uses_all"]=len(indices)==len(facts)
        x["omitted"]=len(facts)-len(indices)
        x["two_"+ops[0]]=len(indices)==2
        for i,(f,_) in enumerate(desc[0]):
            if i not in indices:
                x["omit_topic"]=x.get("omit_topic",0)+f["topic"]
                x["omit_unit"]=x.get("omit_unit",0)+f["unit"]
        yield program,x


def score(params,parts):
    source,question,facts = parts
    desc = describe(source,question)
    intent = features.intent(desc)[1]
    weight = params["prior"]
    intent["semantic"] = weight*semantics.intent(question,desc)
    compute,certainty = selector.rank(params["intent"],enumerate([{},intent]))
    if compute:
        def programs():
            for p,x in options(facts,desc,params["extra"]):
                x["semantic"] = weight*semantics.operation(question,desc,p)
                yield arithmetic.execute(facts,p),x
        result = selector.rank(params["compute"],programs())
    else:
        result = selector.rank(params["extract"],((v,f) for v,(f,_) in zip(facts,desc[0],strict=True)))
    if result:
        value,margin = result
        return Proposal(str(value),facts,"calculate" if compute else "quantity"),min(certainty,margin)


def propose(params,text):
    parts = parse(text)
    result = score(params,parts) if parts else None
    if result and result[1]>=params["margin"]:
        return result[0]


def apply(tok,before,choice,cap):
    previous,stop,used,route = before
    if (choice is None or not stop or used>=cap or route not in ("fallback","grounded","evidence")
            or previous.strip().isnumeric() or re.fullmatch(r"[-+−]\s*\d+",previous.strip())):
        return before
    value = choice.value
    # A draft containing a single plausible result can have the right value
    # with extra units or prose. Preserve that value when removing formatting.
    nums = re.findall(r"\d+",previous)
    if nums:
        if (len(nums)!=1 or len(nums[0])>7 or not nums[0].isascii()
                or re.search(r"[-+−.]\s*\d|\d\s*[%/]|=",previous)):
            return before
        if int(nums[0]) in arithmetic.plausible(choice.facts):
            value = nums[0]
    if not value.isascii() or not value.isdigit():
        raise ValueError("Result must contain only digits")
    answer,ended,cost,_ = completion(tok,value,choice.route,cap-used)
    if ended and answer==value:
        return answer,True,used+cost,choice.route if value==choice.value else "normalize"
    return before
