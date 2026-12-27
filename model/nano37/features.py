"""Inputs for joint learning. All evidence features come from the prompt."""
from collections import Counter, defaultdict

import numpy as np
from model.nano36 import features as earlier
from model.nano36.features import prior, lexicon, KEEP, READ, UNKNOWN, PROGRAM, SLOTS

WIDTH = earlier.WIDTH + 10
STOP = frozenset("a the an he she it of to there in on at for from with which what where when how who "
                 "as was were is are be or and did have has had by can do does that his her its their".split())


def parse(q, vocab):
    parsed = earlier.parse(q,vocab)
    if parsed is None:
        return
    raw, ids, shape = parsed
    roots = [earlier.root(prior.key(x)) for x in raw]
    sent = np.cumsum(shape[1:,13]).astype(int)
    query = {s for s,h in zip(roots,shape[1:],strict=True) if h[1]}
    # Describe overlap, distance and paths through repeated terms. There is
    # no gold span, list of answer options or decoder output in the features.
    mentions = defaultdict(list)
    for j,(s,h) in enumerate(zip(roots,shape[1:],strict=True)):
        if not h[1] and len(s)>1 and s.isalpha() and s not in STOP:
            mentions[s].append(j)
    overlap = Counter()
    links = defaultdict(set)
    anchors = []
    for s,locs in mentions.items():
        sentences = set(sent[locs])
        if s in query:
            anchors.extend(locs)
            for i in sentences:
                overlap[i] += 1./len(locs)
        elif len(sentences) == 2:
            a,b = sentences
            links[a].add(b)
            links[b].add(a)
    reach = {i:max((overlap[j] for j in others),default=0.) for i,others in links.items()}
    extra = np.zeros((len(ids),WIDTH-earlier.WIDTH),np.float32)
    for i,(s,n) in enumerate(zip(roots,sent,strict=True)):
        left, right, same = 0., 0., 0.
        for j in anchors:
            distance = 1./(1.+abs(i-j))
            if j < i:
                left = max(left,distance)
            elif j > i:
                right = max(right,distance)
            if n==sent[j]:
                same = max(same,distance)
        extra[i+1] = (left,right,same,min(2.,overlap[n]),min(2.,reach.get(n,0.)),
                      min(2.,max((reach.get(j,0.) for j in links[n]),default=0.)),
                      len(mentions.get(s,()))==2, s in STOP, s in query, min(1.,len(links[n])/3))
    return raw,ids,np.concatenate((shape,extra),axis=1)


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
    shape[:,:,earlier.WIDTH-1][drop] = 1.
    return ids, shape, labels
