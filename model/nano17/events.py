"""Ground quantities in their local events and compose through frozen digit cells."""
from dataclasses import dataclass
import re

from model.nano16.program import Invalid
from model.nano16.story import decode

_UNIT = re.compile(r"\b(?:each|apiece|per|every|of|containing|holding|with|in each)\b")
_NUMBER = re.compile(r"\b[0-9]{1,3}\b")
_ASK = re.compile(r"\b(?:how many|how much|what (?:is|was|number)|what's|find the|count the)\b",re.I)
_DENY = re.compile(r"[$%+/=*]|\d[.,:-]\d|\b(?:ratio|twice|half|double|average|percent|"
                   r"explain|json|python|function|equation|remainder|divided|quarter|"
                   r"would|might|out of|more than|less than|fewer than|as many|combined)\b",re.I)
_PLACE = re.compile(r"\b(?:aisle|bin|rack|shelf|locker|room|route|label|numbered|marked|dated|age|code|id)\s*(?:number\s*)?$")
_STOP = set("A An The There They He She It Each After At In Then Before When Later Next On How "
            "What Give Only Return Respond Write Reply Just Output Please Finally Now During Initially "
            "First By That This Today Yesterday And If With From To Another One For As Of".lower().split())


@dataclass(frozen=True)
class Event:
    amount: str
    # The lexical feature and participant perspective are shared across items,
    # numbers, names and question paraphrases.
    cues: tuple
    recipient: bool
    grouped: bool
    structural: str = ""


def parse(text):
    if len(text)>1536 or text.count("?")!=1 or _DENY.search(text):
        raise Invalid
    before,tail = text.split("?")
    if re.search(r"\d|\b(?:after|then|instead|actually|also|unless|except|if|assuming|ignore|suppose)\b",tail,re.I):
        raise Invalid
    if re.search(r"\b(?:the rest|all of|remaining ones|gave everything|everything else)\b",before,re.I):
        raise Invalid
    question = list(_ASK.finditer(before))
    if not question:
        raise Invalid
    cut = question[-1].start()
    body,ask = before[:cut],before[cut:].lower()
    if re.search(r"\d|\b(?:originally|at first|start|initially|before|gave|sold|received|bought)\b",ask):
        raise Invalid
    if not re.search(r"\b(?:remain|remains|remaining|left|have|has|holds?|total|count|final|in stock|are there)\b",ask):
        raise Invalid
    amounts = list(_NUMBER.finditer(body))
    if not 2<=len(amounts)<=8 or len(amounts)!=len(re.findall(r"\d+",body)):
        raise Invalid
    people = {w.lower() for w in re.findall(r"\b[A-Z][a-z]+\b",body) if w.lower() not in _STOP}
    requested = {w.lower() for w in re.findall(r"\b[A-Z][a-z]+\b",before[cut:])
                 if w.lower() not in _STOP}
    if requested - people:
        raise Invalid
    targets = people.intersection(ask.split())
    if len(targets)>1:
        raise Invalid
    who = next(iter(targets),None)
    events = []
    seen = False
    item = None
    receiving = False
    for i,num in enumerate(amounts):
        left = body[amounts[i-1].end() if i else 0:num.start()].lower()
        right = body[num.end():amounts[i+1].start() if i+1<len(amounts) else cut].lower()
        near = re.split(r"[.;:!?\n]|\b(?:then|and|but)\b",left)[-1]
        tokens = re.findall(r"[a-z]+",near)
        names = [w for w in tokens if w in people]
        if _PLACE.search(left) or re.search(r"\b(?:not|never|didn't|doesn't)\b",near):
            events.append(Event(num[0],(),False,False,"ignore"))
            continue
        # Do not transfer quantities across units. A missing unit can
        # refer back to the stock, as in "gains three more".
        unit = re.match(r"\s*(?:(?:more|new|additional|extra|other)\s+)*([a-z]+)",right)
        noun = unit[1] if unit else None
        if noun in {"more","away","to","from","of","each","and","then","but","in","on","for","back","out","additional","extra"}:
            noun = None
        # Only adjacent, explicitly linked quantities can form a product.
        grouped = (i+1<len(amounts) and len(right.split())<=7
                   and not re.search(r"[.;]|\b(?:and|then|but)\b",right)
                   and bool(_UNIT.search(right)))
        if not grouped and noun:
            if item and noun.removesuffix("s")!=item.removesuffix("s"):
                raise Invalid
            item = noun
        if i and events[-1].grouped:
            events.append(Event(num[0],(),False,False,"*"))
            continue
        if not seen:
            if names and who and names[0]!=who:
                raise Invalid
            who = who or (names[0] if names else None)
            events.append(Event(num[0],(),False,grouped,"start"))
            seen = True
            continue
        # In "Jo sends Lia three" and "Jo sends three to Lia", reverse
        # perspective for Lia. Reject ambiguous unrelated subjects.
        if receiving and not names and not {"her","him","them"}.intersection(tokens):
            raise Invalid
        recipient = receiving and not names
        if who and names and names[0]!=who:
            tail = re.split(r"[.;,\n]|\band\b",right)[0].split()
            if who in names[1:] or who in tail or {"her","him","them"} & set(tokens+tail):
                recipient = True
            elif not ({"to","from","by"} & set(tokens[:tokens.index(names[0])])):
                raise Invalid
        receiving = recipient
        cues = tuple(w for w in tokens[-8:] if w not in people)
        events.append(Event(num[0],cues,recipient,grouped))
    if not seen or len(events)<2 or events[-1].grouped:
        raise Invalid
    target = re.match(r"how many ([a-z]+)",ask)
    if target and item and target[1] not in {"does","do","did","are","remain","were","of","more","will","is"}:
        if target[1].removesuffix("s")!=item.removesuffix("s"):
            raise Invalid
    return events


def features(event):
    for cue in event.cues:
        yield cue,1.
        if len(cue)>3:
            yield "prefix:"+cue[:3],.35
            yield "suffix:"+cue[-3:],.15


def margin(weights,event):
    return sum(weights.get(key,0.)*value for key,value in features(event))


def direction(weights,event):
    # Require lexical evidence as well as a margin. Similar spelling
    # alone is unreliable for an unfamiliar event.
    score = margin(weights,event)
    if abs(score)<.4 or not any(abs(weights.get(w,0))>.25 for w in event.cues):
        raise Invalid
    return "+" if (score>0)!=event.recipient else "-"


def plan(weights,events):
    operations = []
    for e in events:
        label = e.structural or direction(weights,e)
        operations.append("group"+label if not e.structural and e.grouped else label)
    if not set(operations).intersection({"+","-","group+","group-","*"}):
        raise Invalid
    return operations


def predict(weights,text,table):
    try:
        events = parse(text)
        return decode(table,[e.amount for e in events],plan(weights,events))
    except Invalid:
        return None
