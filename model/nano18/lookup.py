"""Discriminative copy head for a natural-language query over Python declarations."""
from collections import Counter
import math
import re

DECL = re.compile(r"(?:async\s+)?\bdef\s+([A-Za-z_]\w*)\s*\(")
WORDS = re.compile("[A-Za-z]{2,}")
SKIP = frozenset("""the and for from class that which name given this returns return also string
function python input output list value object identifier named only code method file
using with into all each does will where how what any can used use one set two None true
false has are when than they should must shall their your exact described below
above function provides please identify finds given name called find print answer""".casefold().split())


ALIASES = {"trim":"strip", "uppercase":"upper", "lowercase":"lower"}


def terms(text):
    text = re.sub(r"([a-z])([A-Z])",r"\1 \2",text)
    for word in WORDS.findall(text.casefold()):
        word = ALIASES.get(word,word)
        if word in SKIP or len(word)<3:
            continue
        for end in ("ing","ies","ed","es","s","e"):
            if word.endswith(end) and len(word)>=len(end)+3:
                word = word[:-len(end)]+("y" if end=="ies" else "")
                break
        if word not in SKIP:
            yield word


def score_features(parts,query):
    words = Counter(terms(query))
    if not words:
        return []
    heads = [set(terms(name)) for name,_ in parts]
    bodies = [list(terms(body)) for _,body in parts]
    df = Counter(w for name,body in zip(heads,bodies) for w in name.union(body))
    n = len(parts)
    idf = {w:math.log((n+1)/(1+df[w]))+.1 for w in words}
    result = []
    for head,body in zip(heads,bodies):
        counts = Counter(body)
        shared = counts.keys() & words.keys()
        names = head & words.keys()
        matches = sum(idf[w] for w in sorted(shared))
        overlap = sum(idf[w] for w in sorted(names))
        result.append((
            overlap, overlap/max(1,len(head)), float(bool(head) and head<=words.keys()),
            matches, matches/math.sqrt(1+len(body)/20),
            sum(idf[w]*min(counts[w],3) for w in sorted(shared)),
            sum(w in words and z in words for w,z in zip(body,body[1:]))**.5,
            sum(idf[w] for w in sorted(names & shared))))
    return result


def candidates(text):
    if len(text)>12000:
        return
    found = list(DECL.finditer(text))
    if not 2<=len(found)<=16:
        return
    query = text[:found[0].start()]
    if not (re.search(r"\b(?:name|identifier|called|which|identify)\b",query,re.I)
            and re.search(r"\b(?:function|method|routine|definition|callable)\b",query,re.I)):
        return
    parts = [(m[1],text[m.end():found[i+1].start() if i+1<len(found) else None])
             for i,m in enumerate(found)]
    if len(set(n for n,_ in parts))!=len(parts):
        return
    features = score_features(parts,query)
    if features:
        return [name for name,_ in parts],features


def predict(weights,text):
    data = candidates(text)
    if not data:
        return
    names,features = data
    scores = [sum(x*y for x,y in zip(f,weights,strict=True)) for f in features]
    i,j = sorted(range(len(names)),key=scores.__getitem__,reverse=True)[:2]
    if scores[i]-scores[j]>.05:
        return names[i]
