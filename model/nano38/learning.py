"""Matched budgets, whole-example padding and deterministic ordering for a causal pilot."""
from collections import defaultdict
from random import Random
import math

import numpy as np

from model.nano.tokenizer import ASSISTANT, BOS, USER
from .prepare import SEED

CAP = 2048
PEAK = 1.5e-5
STEPS = 8


def schedule(rows):
    buckets = defaultdict(list)
    for i,seq in enumerate(rows):
        width = ((len(seq)-2)//16+1)*16
        if not 16 <= width <= 384:
            raise ValueError("Unreviewed sequence length")
        buckets[width].append(i)
    rng = Random(SEED)
    groups = []
    for width,indices in sorted(buckets.items()):
        rng.shuffle(indices)
        n = CAP//width
        groups.extend((width,indices[j:j+n]) for j in range(0,len(indices),n))
    rng.shuffle(groups)
    return groups


def batch(rows, width, indices):
    x = np.full((len(indices),width+1),BOS,dtype=np.int32)
    for j,i in enumerate(indices):
        seq = rows[i]
        x[j,:len(seq)] = seq
    y = x[:,1:]
    active = (y!=BOS) & (y!=USER) & (y!=ASSISTANT)
    answer = active & (np.cumsum(x[:,:-1]==ASSISTANT,axis=1)>0)
    # Preserve a dense language signal, but give each answer roughly
    # the same extra weight regardless of the length of the solution.
    weights = active + answer*(64/answer.sum(axis=1,keepdims=True).clip(min=1))
    return x,weights.astype(np.float32),int(active.sum()),int(answer.sum())


def rate(index, count):
    return PEAK*min(1., index/120)*(.55+.45*math.cos(math.pi*index/count))


def choose(records):
    if set(records)!={"last_two","full"}:
        raise ValueError("Need both trained configurations")
    a,b = records.values()
    if any(a[k]!=b[k] for k in ("order","steps","targets","answer_targets","before")):
        raise ValueError("Different matched budgets or baselines")
    def priority(name):
        m = records[name]["after"]
        return (m["lost"],-m["tasks"]-m["article"],m["loss"])
    return min(("last_two","full"),key=priority)
