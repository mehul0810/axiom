"""Bounded positive and negative entailment. Unknown is never evidence for no."""
from collections import defaultdict
import re

from model.nano16.relations import _tag

_CHOICE = re.compile(r"\b(yes|true)\b[\s,'\"/|]*(?:or[\s'\"/]*)?\b(no|false)\b", re.I)
_ASK = re.compile(r"\b(is|are|was|were|does|did|can|will|has|do)\s+(.+)$", re.I)
_SKIP = re.compile(r"\b(?:answer|respond|reply|return|output|write|give|say|use)\b", re.I)


def _order(rows, query, table):
    edges = defaultdict(set)
    axes = set()
    for j,row in enumerate([*rows, query]):
        words = row.split()
        labels = [_tag(table, " ".join(words[max(i-1,0):i+1])) or _tag(table,w)
                  for i,w in enumerate(words)]
        hits = [i for i,label in enumerate(labels) if label]
        if len(hits)!=1 or {"not","never"} & set(row.casefold().split()):
            return None
        i, = hits
        names = [w for w in words if w.istitle() and w.lower() not in
                 ("is","was","does","did","can","will","the","in","has","are","were","do")]
        if len(names)!=2 or not words.index(names[0])<i<words.index(names[1]):
            return None
        axis,direction = labels[i].split("/")
        axes.add(axis)
        a,b = names if direction=="high" else names[::-1]
        if j<len(rows):
            edges[a].add(b)
    if len(axes)!=1:
        return None
    # The transitive closure must represent a strict partial order.
    for mid in list(edges):
        for targets in edges.values():
            if mid in targets:
                targets.update(edges[mid])
    if any(x in ys for x,ys in edges.items()):
        return None
    if b in edges[a]:
        return True
    if a in edges[b]:
        return False


def _property(phrase):
    words = phrase.lower().split()
    if not words:
        return None
    negative = "not" in words or "never" in words
    tokens = [w for w in words if w not in
              {"a","an","the","is","are","was","were","does","do","did","not","never","can","will"}]
    if not 1<=len(tokens)<=3:
        return None
    return " ".join(w.removesuffix("s") if len(w)>3 and not w.endswith("ss") else w
                    for w in tokens),negative


def _entails(rows,ask):
    query = _ASK.fullmatch(ask)
    if not query:
        return None
    parts = query[2].split()
    if parts[0].lower()=="the":
        parts = parts[1:]
    if len(parts)<2:
        return None
    subject,target = parts[0].casefold(),_property(" ".join(parts[1:]))
    if target is None:
        return None
    known = set()
    rules = []
    for row in rows:
        s = row.casefold().removeprefix("the ")
        rule = re.fullmatch(r"(every|all|each|no|any) (\w+) (.+)",s)
        conditional = re.fullmatch(r"if (?:a |the )?(\w+) (.+?)(?:,| then) (?:then )?(?:it|they|he|she|\1) (.+)",s)
        if rule:
            x,y = _property(rule[2]),_property(rule[3])
            if y and rule[1]=="no":
                y = y[0],not y[1]
        elif conditional:
            x,y = _property(conditional[2]),_property(conditional[3])
            if conditional[1] not in {"someone","something","anyone","anything","one",subject}:
                continue
        elif s.startswith(subject+" "):
            for clause in re.split(" and | but ",s[len(subject)+1:]):
                fact = _property(clause)
                if fact:
                    known.add(fact)
            continue
        else:
            continue
        if x and y:
            rules.append((x,y))
    for _ in range(len(rules)):
        size = len(known)
        known.update(y for x,y in rules if x in known)
        if len(known)==size:
            break
    if any((p,not sign) in known for p,sign in known):
        return None
    if target in known:
        return True
    if (target[0],not target[1]) in known:
        return False


def predict(table,text):
    if len(text)>2048 or text.count("?")!=1:
        return None
    choice = _CHOICE.search(text)
    if not choice or choice[1].casefold()+choice[2].casefold() not in {"yesno","truefalse"}:
        return None
    before = text.partition("?")[0]
    rows = [x.strip() for x in re.split(r"[.;:\n]",before) if x.strip()]
    if not 2<=len(rows)<=32:
        return None
    ask = rows.pop()
    rows = [s for s in rows if not _SKIP.match(s) and not _CHOICE.search(s)]
    body = " ".join(rows+[ask])
    if not rows or not _ASK.match(ask) or re.search(
            r"n['’]t\b|\b(?:unless|except|either|or|maybe|might|could|will|would|did|can|was|were)\b",body,re.I):
        return None
    if any(_tag(table,w) for w in body.split()):
        value = _order(rows,ask,table)
    else:
        value = _entails(rows,ask)
    if value is not None:
        return choice[1 if value else 2]
