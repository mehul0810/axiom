"""Build labeled contrasts only from frozen modern training paragraphs."""
import re

import numpy as np
from model.nano.tokenizer import ASSISTANT,EOS
from model.nano11.sources import normal
from model.nano_lab import curriculum
from model.nano_lab.encoding import encode_pairs


def eligible(a,b):
    """The foil must be a verified answer for another question about the same text."""
    if (a[0]!=b[0] or normal(a[1])==normal(b[1]) or normal(a[2])==normal(b[2])
            or any(normal(s) in ("","unknown") for s in (a[2],b[2]))):
        return False
    shared = set(a[1].splitlines()).intersection(b[1].splitlines())
    for text in shared:
        spans = []
        for answer in (a[2],b[2]):
            pattern = r"(?<!\w)"+re.escape(answer)+r"(?!\w)"
            match = re.search(pattern,text)
            if (not match or any(len(re.findall(pattern,q,re.I))!=1 for q in (a[1],b[1]))):
                break
            spans.append(match.span())
        if len(spans)==2:
            first,last = sorted(spans)
            if first[1]<=last[0]:
                return True
    return False


def contrasts(turns):
    seen = set()
    for a,b in zip(turns[::2],turns[1::2],strict=True):
        if not eligible(a,b):
            continue
        rows = [(a[1],a[2]),(a[1],b[2]),(b[1],b[2]),(b[1],a[2])]
        keys = {normal(a[1]),normal(b[1])}
        if not seen.isdisjoint(keys):
            raise ValueError("Repeated training question")
        seen.update(keys)
        yield a[0],rows


def encode(tok,groups):
    seqs = list(encode_pairs(tok,(row for _,items in groups for row in items)))
    if len(seqs)!=4*len(groups) or max(map(len,seqs))>2048:
        raise ValueError("Incomplete training examples")
    return [seqs[i:i+4] for i in range(0,len(seqs),4)]


def batch(groups):
    """Even sequences carry positive token labels. Foils never get a positive label."""
    if any(len(group)!=4 for group in groups):
        raise ValueError("Incomplete contrast")
    x,mask = curriculum.batch([seq for group in groups for seq in group],False)
    n = mask.sum(1).astype(np.int32)
    if (min(n)<2 or np.any((x==ASSISTANT).sum(1)!=1) or np.any((x==EOS).sum(1)!=1)):
        raise ValueError("Expected one complete nonempty answer")
    start = mask.argmax(axis=1)
    width = int(8*((max(n)+7)//8))
    offset = np.arange(width)
    valid = offset[None,:]<n[:,None]
    pos = np.where(valid,start[:,None]+offset[None,:],0)
    target = x[np.arange(len(x))[:,None],pos+1]
    if not np.all(target[np.arange(len(x)),n-1]==EOS):
        raise ValueError("EOS is not the final label")
    return x,pos.astype(np.int32),target,valid.astype(np.float32)
