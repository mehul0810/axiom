"""Align original word boundaries with the final BPE piece at each position."""
from bisect import bisect_left,bisect_right
import numpy as np

from model.nano.tokenizer import BOS,USER
from model.nano12 import spans

DEFER,SPAN,TYPED,NUMBER = range(4)
ACTIONS = ("defer","span","typed","number")


def encode(tok,text,encoding=None):
    row = spans.features(text)
    if row is None:
        return None
    if encoding is None:
        encoding = tok.bpe.encode(text,add_special_tokens=False)
    token_ids = np.array([BOS,USER,*[tok.ids[i] for i in encoding.ids]],np.int32)
    ends = [end for _,end in encoding.offsets]
    # A split UTF-8 character can give several pieces the same end offset.
    # If the word ends inside a merged piece, use the first covering piece.
    offsets = np.array([2+max(bisect_left(ends,m.end()),bisect_right(ends,m.end())-1)
                        for m in row[0]],np.int32)
    if not len(ends) or offsets[-1]>=len(token_ids):
        raise ValueError("Word alignment outside input")
    return row,token_ids,offsets


def inputs(rows):
    n = max(len(ids) for _,ids,_ in rows)
    width = next(w for w in (32,64,96,128,192,256,384,512,768,1024,1536,2048) if w>=n)
    words,flags,mask = spans.batch([r[0] for r in rows])
    positions = np.zeros_like(words)
    tokens = np.full((len(rows),width),BOS,np.int32)
    for j,(_,ids,offsets) in enumerate(rows):
        tokens[j,:len(ids)] = ids
        positions[j,:len(offsets)] = offsets
    return tokens,positions,words,flags,mask
