"""Word features, occurrence links and literal positions. No answer features."""
import numpy as np

from model.nano12 import spans

EXTRA = 8
ACTIONS = ("preserve","number","word")
KEEP,NUMBER,WORD = range(len(ACTIONS))
OPS = ("+","-","*","//","%","r-","r//","r%")


def encode(text):
    row = spans.features(text)
    if row is None:
        return None
    pieces,ids,flags = row
    n = len(pieces)
    extra = np.zeros((n,EXTRA),np.float32)
    ptr = np.arange(n,dtype=np.int32)
    last = {}
    numbers = []
    for i,p in enumerate(pieces):
        w = p[0]
        extra[i,0] = (i+1)/n
        if w.isdecimal():
            # Literal identity is irrelevant to the placement of a quantity.
            ids[i] = 0
            flags[i,8] = 0
            if len(numbers)<4:
                extra[i,1+len(numbers)] = 1
            numbers.append(i)
        elif w.isalpha():
            key = w.casefold()
            if key in last:
                ptr[i] = last[key]
                extra[i,5] = 1
            last[key] = i
    for i,p in enumerate(pieces):
        if p[0].isalpha() and not extra[i,5] and last[p[0].casefold()]!=i:
            ptr[i] = last[p[0].casefold()]
            extra[i,6] = 1
    extra[:,7] = min(len(numbers),5)/5
    return pieces,ids,np.concatenate([flags,extra],axis=1),ptr,numbers


def inputs(rows):
    width = max(len(row[0]) for row in rows)
    n = next(n for n in (24,32,48,64,96,128,192,256) if n>=width)
    ids = np.zeros((len(rows),n),np.int32)
    x = np.zeros((*ids.shape,spans.FEATURES+EXTRA),np.float32)
    mask = np.zeros_like(ids,dtype=bool)
    link = np.zeros_like(ids)
    for i,(pieces,words,flags,ptr,_) in enumerate(rows):
        w = len(pieces)
        ids[i,:w],x[i,:w],link[i,:w],mask[i,:w] = words,flags,ptr,True
    return ids,x,link,mask
