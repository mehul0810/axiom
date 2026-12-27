"""Compact bidirectional prefixes. Only the code suffix has causal visibility."""
import numpy as np
from . import features as f


def masked(rows, rng):
    n = ((max(map(len, rows))+15)//16)*16
    ids = np.zeros((len(rows), n), np.int32)
    where = np.zeros((len(rows), 16), np.int32)
    labels = np.zeros_like(where)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = row
        options = np.flatnonzero(row >= f.OFFSET)
        count = min(16, max(1, round(.15*len(options))))
        positions = rng.choice(options, count, replace=False)
        where[i, :count] = positions
        labels[i, :count] = row[positions]
        ids[i, positions] = f.MASK
    return ids, where, labels


def joint(rows, vocab_size, rng):
    n = max(len(x)+len(code) for x, _, _, _, code in rows)
    width = 16*((n+15)//16)
    ids = np.zeros((len(rows), width), np.int32)
    feats = np.zeros((*ids.shape, f.WIDTH), np.float32)
    cuts = np.empty(len(rows), np.int32)
    modes, targets = np.empty_like(cuts), np.empty_like(cuts)
    labels = np.full_like(ids, -1)
    for i, (x, shape, kind, target, code) in enumerate(rows):
        cut = len(x)
        ids[i,:cut] = x
        feats[i,:cut] = shape
        cuts[i], modes[i], targets[i] = cut, kind, target
        if code:
            ids[i,cut] = f.START
            ids[i,cut+1:cut+len(code)] = np.asarray(code[:-1])+vocab_size
            labels[i,cut:cut+len(code)] = code
    # Simulate unfamiliar names and nouns. Word-level labels stay in place.
    eligible = (ids >= f.OFFSET) & (ids < vocab_size) & (feats[:,:,3] > 0)
    rate = .04 + .32*feats[:,:,4]
    ids[eligible & (rng.random(ids.shape) < rate)] = f.UNK
    return ids, feats, cuts, modes, targets, labels
