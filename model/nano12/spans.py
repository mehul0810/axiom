"""Prompt-only lexical features shared by training and incremental generation."""
from collections import Counter
import hashlib
import re

import numpy as np

WORD = re.compile(r"\w+|[^\w\s]")
BUCKETS = 4096
FEATURES = 20
LIMIT = 256


def features(text):
    """Keep offsets into the original Unicode string, never reconstructed words."""
    pieces = list(WORD.finditer(text))
    if not 0 < len(pieces) <= LIMIT:
        return None
    keys = [m[0].casefold() for m in pieces]
    counts = Counter(keys)
    ids, values = [], []
    seen = set()
    for i, (match, key) in enumerate(zip(pieces,keys,strict=True)):
        word = match[0]
        before = text[pieces[i-1].end() if i else 0:match.start()]
        after = text[match.end():pieces[i+1].start() if i+1<len(keys) else len(text)]
        # Fixed hash vocabulary, independent of corpus order or Python's hash seed.
        ids.append(int.from_bytes(hashlib.blake2s(key.encode(),digest_size=2).digest(),"little")%BUCKETS)
        values.append([word.isalpha(), word.isnumeric(), word.isalnum(), word.isupper(),
                       word.islower(), word.istitle(), any(c.isdigit() for c in word),
                       "_" in word, min(len(word),16)/16, not before, not after,
                       "\n" in before, "\n" in after, i==0, i+1==len(keys),
                       counts[key]==1, counts[key]==2, counts[key]>2, key in seen,
                       word.isascii()])
        seen.add(key)
    return pieces, np.asarray(ids,np.int32), np.asarray(values,np.float32)


def target(text, answer, pieces):
    """Convert an exact, unique positive label to two inclusive word indices."""
    start = text.find(answer)
    if not answer.strip() or start<0 or text.find(answer,start+1)>=0:
        raise ValueError("Answer must be a unique literal span")
    begin = {m.start():i for i,m in enumerate(pieces)}
    end = {m.end():i for i,m in enumerate(pieces)}
    if start not in begin or start+len(answer) not in end:
        raise ValueError("Answer is not aligned to word boundaries")
    return begin[start],end[start+len(answer)]


def batch(rows):
    """Right pad to a short list of widths to bound memory and compilation."""
    width = max(len(row[0]) for row in rows)
    width = next(n for n in (32,64,96,128,192,LIMIT) if n>=width)
    ids = np.zeros((len(rows),width),np.int32)
    x = np.zeros((*ids.shape,FEATURES),np.float32)
    mask = np.zeros_like(ids,dtype=bool)
    for i,(_,words,flags) in enumerate(rows):
        n = len(words)
        ids[i,:n], x[i,:n], mask[i,:n] = words, flags, True
    return ids,x,mask
