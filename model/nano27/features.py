"""Question-to-evidence features shared by the small conditional ranking models."""
from collections import Counter
from itertools import permutations
import re

from model.nano25 import reader
from . import arithmetic

_STOP = reader._STOP | set("total number count all altogether combined left remain now return".split())
_GAIN = re.compile(r"\b(?:gain\w*|add\w*|receiv\w*|arriv\w*|join\w*|more|another|extra|"
                   r"additional|bought|found|brought|restock\w*|deliver\w*|board\w*|returned|came in)\b")
_LOSS = re.compile(r"\b(?:sold|lost|gave|gives|spent|used|sent|remove\w*|leave\w*|left|broke|"
                   r"discard\w*|broken|took|off|damag\w*|depart\w*|donat\w*|out|away|lent|borrowed)\b")
_RATE = re.compile(r"\b(?:each|every|per|apiece|rows? of|times)\b")
_SIGNALS = {
    "union": r"total|together|altogether|combined|both|sum|in all|across|overall|entire|all the",
    "difference": r"difference|more|less|fewer|exceed\w*|longer|shorter|extra|apart|than|gap",
    "remaining": r"left|remain\w*|still|rest|unused|short|available|need\w*|missing",
    "after": r"now|finally|after\w*|end|currently|then|finish\w*|last|once|final",
    "before": r"initial\w*|before|original\w*|first|start\w*|beg\w*|opening",
    "rate": _RATE.pattern,
    "share": r"equal\w*|evenly|share\w*|split|divid\w*|average|among|between",
    "group": r"full|complete|whole|different|can (?:be|fit|make)|possible",
    "explicit": r"calculate|compute|work out|plus|minus|add|multiply|subtract",
}
_SIGNALS = {k: re.compile(r"\b(?:"+p+r")\b") for k,p in _SIGNALS.items()}


def words(text):
    return [reader._stem(w) for w in re.findall("[a-z]+", text.lower()) if w not in _STOP]


def signals(text):
    return {k for k,p in _SIGNALS.items() if p.search(text)}


def evidence(source, question, matches):
    """Bind descriptors to nearby values, discounting intervening values and clauses."""
    keys = words(question)
    tokens = list(re.finditer("[a-z]+", source))
    forms = [reader._stem(t[0]) for t in tokens]
    freq = Counter(forms)
    for i, m in enumerate(matches):
        lo = matches[i-1].end() if i else 0
        hi = matches[i+1].start() if i+1 < len(matches) else len(source)
        left = re.split(r"[.!?;\n,]|\band\b", source[lo:m.start()])[-1]
        right = re.split(r"[.!?;\n,]|\band\b", source[m.end():hi])[0]
        local = left+" "+right
        unit = words(right)[:1]
        f = dict(first=i == 0, last=i == len(matches)-1, rate=bool(_RATE.search(local)),
                 gain=bool(_GAIN.search(left)), loss=bool(_LOSS.search(left)),
                 event_gain=bool(_GAIN.search(local)), event_loss=bool(_LOSS.search(local)),
                 unit=bool(set(unit).intersection(keys)), topic=bool(keys and keys[0] in unit),
                 initial="before" in signals(question) and i == 0)
        for word in sorted(set(keys)):
            for token, stem in zip(tokens, forms, strict=True):
                if word != stem or token.start() < lo or token.end() > hi:
                    continue
                pre = token.start() < m.start()
                gap = source[token.end():m.start()] if pre else source[m.end():token.start()]
                cost = len(gap.split()) + 6*len(re.findall(r"[.!?;\n]",gap))
                cost += 3*len(re.findall(r",|\b(?:and|while|but|then)\b",gap))
                for key in ("near", "pre" if pre else "post", "unique" if freq[word]==1 else "common"):
                    f[key] = f.get(key, 0.) + 1/(1+cost)
        yield f, unit


def describe(source, question):
    source, question = source.lower(), question.lower()
    matches = list(arithmetic.NUM.finditer(source))
    choices = list(evidence(source, question, matches))
    keys = set(words(question))
    common = keys.intersection(words(source))
    qs, ss = signals(question), signals(source)
    context = {"q/"+key for key in qs} | {"s/"+key for key in ss}
    if _LOSS.search(source):
        context.add("loss")
    if _GAIN.search(source):
        context.add("gain")
    return choices, context, keys, common


def intent(desc):
    choices, context, keys, common = desc
    x = {k: 1. for k in sorted(context)}
    x.update({"term/"+w: .35 for w in sorted(keys)})
    x.update({"new/"+w: .35 for w in sorted(keys-common)})
    x.update(bias=1, missing=len(keys-common), overlap=len(common)/max(1,len(keys)),
             affinity=max(c.get("unique",0) for c,_ in choices),
             relevance=max(c.get("near",0) for c,_ in choices))
    return [{}, x]


def programs(n, extra):
    """Canonicalize simple commutative expressions. Include unseen operand orders."""
    for i,j in permutations(range(n),2):
        for op in arithmetic.OPS:
            if i < j or op in ("-", "//"):
                yield (i,j,op)
    if n >= 3:
        for i,j,k in permutations(range(n),3):
            if i < j:
                for op in ("+", "-", "//"):
                    yield (i,j,"*",k,op)
                yield (i,j,"+",k,"-")
                if j < k:
                    yield (i,j,"+",k,"+")
                yield (k,i,"-",j,"-")
    for program in extra:
        if len(program)>3 and max(s for s in program if type(s) is int) < n:
            yield tuple(program)


def programs_for(facts, desc, extra, *, with_program=False):
    choices, context, _, _ = desc
    # One training event per passage and question. Never use numeric values as features.
    for program in dict.fromkeys(programs(len(facts), extra)):
        try:
            value = arithmetic.execute(facts, program)
        except ValueError:
            continue
        ops = [t for t in program if isinstance(t,str)]
        indices = [i for i in program if type(i) is int]
        prefix = "ops/" + "".join(ops)
        f = {prefix:1, "form/"+str(program):.25, "size/"+str(len(indices)):1}
        for signal in sorted(context):
            f[prefix+"/"+signal] = 1
            for op in ops:
                f["has/"+op+"/"+signal] = 1
        first, second = indices[:2]
        if choices[first][1] and choices[first][1] == choices[second][1]:
            f["same/"+ops[0]] = 1
        for i in indices:
            role = "operand"
            if i == second and ops[0] in ("-", "//"):
                role = "rhs/"+ops[0]
            elif i == indices[-1] and len(ops)>1:
                role = "last/"+ops[-1]
            for feature, x in choices[i][0].items():
                f["all/"+feature] = f.get("all/"+feature,0)+x
                f[role+"/"+feature] = f.get(role+"/"+feature,0)+x
        yield (program if with_program else value), f


def spans(source, question):
    """Adapt the retained reader's span representation with contextual polarity."""
    negative = bool(re.search(r"\b(?:not|never|failed|instead|rejected|declined)\b", question, re.I))
    for value, vector in reader._features(source,question):
        # Repeated spans cannot be assigned a unique polarity.
        occurrences = list(re.finditer(r"(?<!\w)"+re.escape(value)+r"(?!\w)",source,re.I))
        words_before = source[:occurrences[0].start()].lower() if len(occurrences)==1 else ""
        cue = re.split(r"[.!?;\n,]|\bbut\b",words_before)[-1].split()[-5:]
        denied = bool({"no","not","never","without","declined","rejected"}.intersection(cue))
        mapping = {str(i):float(x) for i,x in enumerate(vector) if x}
        mapping.update(negative=negative, denied=denied, matches=negative and denied,
                       absent=bool(re.search(r"\b(?:unstated|unspecified|unknown|unrecorded|"
                                             r"no mention|never (?:said|named|recorded))\b",source,re.I)))
        yield value, mapping
