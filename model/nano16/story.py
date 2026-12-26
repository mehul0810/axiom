"""Learned event labels refer to quantities in the text. Identity is masked."""
from functools import lru_cache
from hashlib import blake2s
import re

import numpy as np

from .program import Invalid, reduce_cell

ACTIONS = ("start","+","-","*","//","%","r-","ignore","group+","group-")
BUCKETS = 32768
WINDOW = 6
TOKEN = re.compile(r"\w+|[^\w\s]")


@lru_cache(maxsize=32768)
def bucket(key):
    return int.from_bytes(blake2s(key.encode(),digest_size=2).digest(),"little") % BUCKETS


def features(words):
    masked = ["#" if w.isdecimal() else w for w in words]
    slots = [i for i,w in enumerate(words) if w.isdecimal()]
    for j,i in enumerate(slots):
        around = ["^"]*WINDOW+masked+["$"]*WINDOW
        window = around[i:i+2*WINDOW+1]
        labels = [f"index{j}",f"count{len(slots)}",f"end{len(slots)-1-j}"]
        labels.extend(f"{k-WINDOW}:{t}" for k,t in enumerate(window))
        labels.extend(f"{'l' if k<WINDOW else 'r'}:{t}" for k,t in enumerate(window))
        labels.extend(f"{a} {b}" for a,b in zip(window,window[1:]))
        yield [bucket(k) for k in labels]


def read(weights, x):
    logits = weights[x].sum(axis=1)
    scores = np.exp(logits-logits.max(axis=1,keepdims=True))
    return scores/scores.sum(axis=1,keepdims=True)


def decode(table, values, labels):
    total = group = None
    for x,action in zip(values,labels,strict=True):
        if action=="ignore":
            continue
        if action=="start":
            if total is not None:
                raise Invalid
            total = x
        elif total is None:
            raise Invalid
        elif group:
            if action!="*":
                raise Invalid
            sign,left = group
            product = reduce_cell(table,"*",left,x)
            total = reduce_cell(table,sign,total,product)
            group = None
        elif action in ("group+","group-"):
            group = (action[-1],x)
        elif action=="r-":
            total = reduce_cell(table,"-",x,total)
        else:
            total = reduce_cell(table,action,total,x)
    if total is None or group or labels.count("ignore")>1:
        raise Invalid
    return total


def predict(weights,text,table):
    if len(text)>1024 or text.count("?")!=1 or re.search(r"[\d][.,]\d|[-+/=*%$]|\b(?:not|never|explain|json|code|equation)\b",text,re.I):
        return None
    words = TOKEN.findall(text.casefold())
    values = [w for w in words if w.isdecimal()]
    if not 3<=len(values)<=5 or any(not x.isascii() or len(x)>3 for x in values):
        return None
    probs = read(weights,np.array(list(features(words))))
    if probs.max(axis=1).min()<.86:
        return None
    try:
        return decode(table,values,[ACTIONS[i] for i in probs.argmax(axis=1)])
    except Invalid:
        return None
