"""Prompt-only features and complete, unambiguous supervised labels."""
from collections import Counter
from functools import lru_cache

import numpy as np
from model.nano35 import features as prior

KEEP, READ, UNKNOWN, PROGRAM = range(4)
WIDTH = prior.WIDTH + 6
SLOTS = 5


def lexicon(rows):
    counts, slots = Counter(), [set() for _ in range(SLOTS)]
    for kind,q,a in rows:
        counts.update(map(prior.key,prior.WORDS.findall(q)))
        if kind == "code":
            for column,value in zip(slots,a,strict=True):
                column.add(value)
    common = sorted(counts,key=lambda w:(-counts[w],w))[:1024]
    return dict(vocab={w:i+prior.OFFSET for i,w in enumerate(common)}, slots=[sorted(s) for s in slots])


@lru_cache(maxsize=8192)
def root(word):
    # Weak morphological links, not an answer rule.
    for suffix in ("ing","ies","ed","es","s"):
        if len(word) > len(suffix)+3 and word.endswith(suffix):
            return word[:-len(suffix)]
    return word


def parse(q,vocab):
    item = prior.words(q,vocab)
    if not item:
        return
    raw, ids, features = item
    keys = [root(prior.key(w)) for w in raw]
    query = {k for k,r in zip(keys,features[1:],strict=True) if r[1]}
    context = Counter(k for k,r in zip(keys,features[1:],strict=True) if not r[1])
    extra = np.zeros((len(ids),6),np.float32)
    explicit = "unknown" in keys
    for i,k in enumerate(keys,1):
        extra[i] = (k in query and context[k]>0, k in query and context[k]==0,
                    explicit, k.isdigit() and len(k)==1, raw[i-1].isnumeric(),
                    ids[i] == prior.UNK)
    return raw, ids, np.concatenate([features,extra],axis=1)


def encode(rows,spec):
    result = []
    for kind,q,a in rows:
        parsed = parse(q,spec["vocab"])
        if parsed is None:
            raise ValueError("Prompt outside budget in "+kind)
        raw, ids, shape = parsed
        mode, pos, slots = KEEP, 0, [0]*SLOTS
        if kind == "code":
            mode = PROGRAM
            slots = [col.index(value) for col,value in zip(spec["slots"],a,strict=True)]
        elif kind == "missing":
            if a != "unknown" or "unknown" not in q.casefold():
                raise ValueError("Unspecified abstention")
            mode = UNKNOWN
        elif a is not None:
            if raw.count(a) != 1 or not shape[raw.index(a)+1,0]:
                raise ValueError("Invalid answer span in "+kind)
            mode, pos = READ, raw.index(a)+1
        result.append((ids,shape,mode,pos,slots))
    return result


def batch(rows,rng):
    n = len(rows)
    width = ((max(len(r[0]) for r in rows)+15)//16)*16
    ids = np.zeros((n,width),np.int32)
    shape = np.zeros((n,width,WIDTH),np.float32)
    labels = np.zeros((n,2+SLOTS),np.int32)
    for j,(x,h,m,p,slots) in enumerate(rows):
        ids[j,:len(x)], shape[j,:len(x)], labels[j] = x,h,[m,p,*slots]
    # Vary lexical identities while retaining question and sentence links.
    drop = (rng.random(ids.shape) < .4) & (shape[:,:,4]>0) & (shape[:,:,3]>0)
    drop &= (labels[:,0] != PROGRAM)[:,None] & (ids >= prior.OFFSET)
    ids[drop] = prior.UNK
    shape[:,:,-1][drop] = 1.
    return ids, shape, labels
