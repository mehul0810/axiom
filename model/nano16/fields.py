"""Sparse request and token classifiers with a flat, typed output grammar."""
import re

from model.nano12.spans import LIMIT, WORD
from model.nano13 import values as v

DEFER, OBJECT, CALL = range(3)
# Group quoted source text and decimal values before classification.
_TOKEN = re.compile(r"""(["'`])([^"'\n`]{1,96})\1|-?\d+(?:\.\d+)?(?!\w)|\w+(?:-\w+)*|[^\s]""")
_LITERALS = {"true":v.TRUE, "false":v.FALSE, "null":v.NULL}


def _shape(m):
    s = m[0]
    if m[1]:
        return "quoted"
    if v.NUMERAL.fullmatch(s):
        return "number"
    if s.isidentifier():
        return "compound" if "_" in s else "title" if s.istitle() else "word"
    return "other"


def features(tokens):
    forms = [_shape(m) for m in tokens]
    words = [m[0].casefold() if form in ("word","title") or len(m[0])==1 and form=="other"
             else "<"+form+">" for m,form in zip(tokens,forms)]
    yield ["bias", *sorted(set(words)), *sorted({a+" "+b for a,b in zip(words,words[1:])})]
    padded = ["^","^",*words,"$","$"]
    for i,form in enumerate(forms):
        a,b,c,d,e = padded[i:i+5]
        yield ["bias","shape "+form,"self "+c,"prev "+b,"next "+d,
               "left "+a+" "+b,"right "+d+" "+e,"both "+b+" "+d,
               "start "+b+" "+form,"end "+form+" "+d]


def decide(table, keys, size):
    scores = [0.]*size
    for key in keys:
        row = table.get(key)
        if row:
            for i,x in enumerate(row):
                scores[i] += x
    best,second = sorted(range(size),key=scores.__getitem__,reverse=True)[:2]
    return best,scores[best]-scores[second]


def _decode(mode, text, tokens, roles):
    words = list(WORD.finditer(text))
    if len(words)>LIMIT or roles.count(v.TOOL)!=int(mode==CALL):
        return None
    starts = {m.start():i for i,m in enumerate(words)}
    ends = {m.end():i for i,m in enumerate(words)}
    tags = [[0,0] for _ in words]
    for m,role in zip(tokens,roles,strict=True):
        if role==v.SKIP:
            if (v.NUMERAL.fullmatch(m[0]) or m[0].casefold() in _LITERALS
                    or (m[1] and m[2] not in ("arguments","name"))):
                return None
            continue
        left,right = m.span(2 if m[1] else 0)
        value = text[left:right]
        if left not in starts or right not in ends:
            return None
        if role in (v.KEY,v.TOOL):
            if not value.isidentifier():
                return None
        elif role==v.TEXT:
            if not m[1] and (not value.isidentifier() or value.casefold() in _LITERALS):
                return None
        elif m[1] or (role!=v.NUMBER and _LITERALS.get(value.casefold())!=role):
            return None
        tags[starts[left]] = [role,ends[right]-starts[left]]
    return v.decode(text,words,tags) or None


def predict(weights,text):
    if not 1<=len(text)<=2048 or "\\" in text:
        return None
    tokens = list(_TOKEN.finditer(text))
    if not 3<=len(tokens)<=LIMIT or any(m[0] in ('"',"'","`","[","]") for m in tokens):
        return None
    # No deletion operation or multi-token unquoted text in this grammar.
    if any(m[0].casefold() in ("omit","exclude","except","ignore","not","never","remove") for m in tokens):
        return None
    if re.search(r"\b(?:only\s+(?:include|keep)|(?:include|keep)\s+only)\b",text,re.I):
        return None
    rows = features(tokens)
    query = next(rows)
    # Require the format marker common to the positive training examples.
    if not set(weights["markers"]).intersection(query) or set(weights["avoid"]).intersection(query):
        return None
    mode,margin = decide(weights["mode"],query,3)
    if not mode or margin<2:
        return None
    # A flat object cannot express nesting. The only nested shape this
    # serializer supports is a single arguments object within a tool call.
    depth = 0
    for i,m in enumerate(tokens):
        if m[0]=="{":
            depth+=1
            if depth>1 and not (mode==CALL and depth==2 and i>=2 and tokens[i-1][0]==":"
                                and (tokens[i-2][2] or tokens[i-2][0])=="arguments"):
                return None
        elif m[0]=="}":
            depth-=1
            if depth<0:
                return None
    if depth:
        return None
    roles = []
    for row in rows:
        role,margin = decide(weights["tokens"],row,v.ROLES)
        if role and margin<.75:
            return None
        roles.append(role)
    for m,role in zip(tokens,roles,strict=True):
        if role in (v.SKIP,v.KEY,v.TOOL) or m[1]:
            continue
        # Reject numeric fragments (.7, 3.2e7) and unquoted prefixes
        # (addresses, paths) instead of silently changing their values.
        if m.start() and text[m.start()-1] not in " \t\n\r=:(":
            return None
        tail = text[m.end():]
        if tail and not re.match(r"[\s,;)}]|\.(?:\s|$)",tail):
            return None
        if role==v.TEXT and re.match(r"\s+\w",tail):
            return None
    return _decode(mode,text,tokens,roles)
