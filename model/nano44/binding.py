"""Rank one-to-one integer assignments. Never evaluate generated code."""
import itertools
import re
import numpy as np
from model.nano42.runtime import requested
from model.nano42.data import correct

SIGNATURE = re.compile(r"\b([A-Za-z_]\w*(?:\.\w+)*)\(\s*(\w+\s*:\s*int(?:\s*,\s*\w+\s*:\s*int)*)\s*\)")
NUMBER = re.compile(r"(?<![\w.])[-+]?\d{1,9}(?!\w|\.\d)")
STOP = re.compile(r"\b(?:cancel|ignore|forbid|instead|unspecified|unknown|missing|unclear|either|ambiguous|avoid|not|never|don't)\b",re.I)


def parse(text):
    if len(text)>4096 or not requested(text):
        return
    signatures = list(SIGNATURE.finditer(text))
    if len(signatures)!=1:
        return
    sig = signatures[0]
    keys = re.findall(r"(\w+)\s*:",sig[2])
    if len(set(keys))!=len(keys) or len(keys)>4:
        return
    body = (text[:sig.start()]+" "+text[sig.end():]).lower().replace("−","-")
    # A conditional instruction about absent data is not itself a missing value.
    body = re.sub(r"\bif\b[^.?!\n]*?\bno_call\b"," ",body)
    if "no_call" in body or STOP.search(body) or re.search(r"\d[.,:/-]\d|\d\s*[+*/]\s*\d",body):
        return
    nums = list(NUMBER.finditer(body))
    if len(nums)!=len(keys):
        return
    return sig[1],keys,body,nums


def features(keys,body,nums):
    edges = []
    for i,key in enumerate(keys):
        parts = key.lower().split("_")
        labels = [key.lower(),*parts] if len(parts)>1 else parts
        row = []
        for j,num in enumerate(nums):
            left = re.findall(r"\w+",body[:num.start()])[-4:][::-1]
            right = re.findall(r"\w+",body[num.end():])[:4]
            def match(token):
                return any(token.rstrip("s")==label.rstrip("s") and token.rstrip("s")
                           for label in labels)
            v = [int(i==j)]
            for side in (left,right):
                v.extend(int(k<len(side) and match(side[k])) for k in range(4))
            v.append(int(bool(re.search(r"\b"+re.escape(key.lower())+r"\s*(?:=|:|of|is|set to)\s*$",body[:num.start()]))))
            row.append(v)
        edges.append(row)
    perms = list(itertools.permutations(range(len(keys))))
    matrix = np.array(edges)[np.arange(len(keys)),np.array(perms)].sum(axis=1)
    return perms,matrix


def render(name,values):
    return name+"("+", ".join(f"{k}={v}" for k,v in values.items())+")"


def resolve(prompt,original,weights):
    parsed = parse(prompt)
    if not parsed or original.strip()=="NO_CALL":
        return original
    name,keys,body,nums = parsed
    values = [int(n[0]) for n in nums]
    perms,x = features(keys,body,nums)
    # Leave any complete call using the supplied values to the frozen parent.
    if any(correct(original,name,dict(zip(keys,order))) for order in itertools.permutations(values)):
        return original
    if weights is None:
        best = perms[0]
    else:
        scores = x@np.asarray(weights)
        if len(scores)>1 and np.sort(scores)[-1]-np.sort(scores)[-2]<1:
            return original
        best = perms[int(scores.argmax())]
    answer = {key:values[j] for key,j in zip(keys,best)}
    text = render(name,answer)
    return text if correct(text,name,answer) else original
