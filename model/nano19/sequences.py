"""Read fully specified, sequential changes to one value. Never evaluate Python."""
from fractions import Fraction
import re

_NUMBERS = dict(zip("zero one two three four five six seven eight nine ten eleven twelve".split(),range(13)))
_START = re.compile(r"(?:start(?:ing)?|begin(?:ning)?)(?: with| at| from)?(?: the number)? (-?\d+)")
_CHANGE = re.compile(
    r"(add|increase by|subtract|decrease by|take away|multiply by|divide by) (-?\d+)"
    r"(?: (?:from|to) (?:it|the (?:result|total|value)))?")
_SCALE = re.compile(r"(double|triple|halve)(?: it| that| this| the (?:value|result|number|total|amount))?")
_ASK = re.compile(r"(?:what (?:is|was) (?:the |my )?(?:final )?(?:number|value|total|answer|result)|"
                  r"what (?:number|value) (?:remains|do (?:you|i) get)|"
                  r"(?:return|give|report|output|reply|answer)(?: with)?(?: only)?(?: the)?"
                  r"(?: final)? (?:answer|integer|number|value|result|total)(?: only)?|"
                  r"(?:an? |the )?(?:integer|answer|number)(?: only))")


def read(text):
    if not 8<len(text)<=500 or re.search(r"\d[.,]\d|[;,.!?]\d|[^\w\s,.;?!'-]",text):
        return
    cleaned = re.sub(r"\s+"," ",text.strip().casefold())
    cleaned = re.sub(r"\b[a-z]+\b",lambda m:str(_NUMBERS.get(m[0],m[0])),cleaned)
    cleaned = re.sub(r"\b(multiply|divide|increase|decrease) (?:it|that|the (?:result|total|value)) by\b",
                     r"\1 by",cleaned)
    parts = re.split(r"(?:[.,;?!]+|\b(?:and then|then|next|after that|finally|and)\b)",cleaned)
    items = [s.strip() for s in parts if s.strip()]
    if not 3<=len(items)<=10:
        return
    first = _START.fullmatch(items[0])
    if not first or len(first[1])>7:
        return
    value = Fraction(first[1])
    if abs(value)>100000:
        return
    steps = []
    done = False
    for part in items[1:]:
        if _ASK.fullmatch(part):
            done = True
            continue
        if done:
            return
        step = _CHANGE.fullmatch(part)
        scale = _SCALE.fullmatch(part)
        if scale:
            op,amount = {"double":("*",2),"triple":("*",3),"halve":("/",2)}[scale[1]]
        elif step and len(step[2])<=6:
            op = {"add":"+","increase by":"+","take away":"-","subtract":"-","decrease by":"-",
                  "multiply by":"*","divide by":"/"}[step[1]]
            if (" from " in part and op!="-" or " to " in part and op!="+"):
                return
            amount = int(step[2])
        else:
            return
        if op=="/" and not amount:
            return
        if op=="+":
            value+=amount
        elif op=="-":
            value-=amount
        elif op=="*":
            value*=amount
        else:
            value/=amount
        if abs(value)>10**9:
            return
        steps.append((op,amount))
    if 2<=len(steps)<=6 and value.denominator==1:
        return int(first[1]),steps,str(value.numerator)
