"""Accumulate equal, task-stratified target counts before clipping and AdamW."""
from dataclasses import dataclass
import math
from random import Random

import numpy as np

from model.nano.tokenizer import ASSISTANT, EOS
from model.nano16.language_data import masked
from model.nano_lab import engine
from .prepare import BUDGET

STEPS = 128
QUOTA = {k: n // STEPS for k, n in BUDGET.items()}
LABELS = sum(QUOTA.values())
POSITIONS = 6144


@dataclass(frozen=True)
class Span:
    kind: str
    row: np.ndarray
    start: int
    end: int


def distribute(kind, rows, steps, quota):
    """Split only the loss mask at boundaries. Always supply the full prefix."""
    bucket = []
    remaining = quota
    for row in rows:
        if row[-1] != EOS or len(row) > 384 or np.count_nonzero(row == ASSISTANT) != 1:
            raise ValueError("Incomplete or oversize example")
        start = list(row).index(ASSISTANT)
        while start < len(row)-1:
            end = min(start + remaining, len(row)-1)
            bucket.append(Span(kind, row, start, end))
            remaining -= end-start
            start = end
            if not remaining:
                yield bucket
                bucket = []
                remaining = quota
                steps -= 1
    if bucket or steps:
        raise ValueError("Wrong number of labels for " + kind)


def updates(rows, seed):
    if set(rows) != set(BUDGET) or any(QUOTA[k]*STEPS != n for k,n in BUDGET.items()):
        raise ValueError("Invalid training allocation")
    streams = []
    for i, (kind, quota) in enumerate(QUOTA.items()):
        ordered = list(rows[kind])
        Random(seed + i).shuffle(ordered)
        streams.append(distribute(kind, ordered, STEPS, quota))
    return [[span for part in group for span in part] for group in zip(*streams, strict=True)]


def batches(spans):
    # Bound padding independently of how long the answers are.
    part = []
    for span in sorted(spans, key=lambda s: len(s.row)):
        width = 32*((len(span.row)+31)//32)
        if part and (len(part) == 24 or (len(part)+1)*width > POSITIONS):
            yield arrays(part)
            part = []
        part.append(span)
    if part:
        yield arrays(part)


def arrays(part):
    x, mask = masked([s.row for s in part])
    for i, s in enumerate(part):
        mask[i, :s.start] = 0
        mask[i, s.end:] = 0
    if x.size > POSITIONS or int(mask.sum()) != sum(s.end-s.start for s in part):
        raise ValueError("Inconsistent prediction mask")
    return x, mask


def step(trainer, gradient, spans, rate):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_map

    counts = dict.fromkeys(QUOTA, 0)
    for span in spans:
        counts[span.kind] += span.end-span.start
    if counts != QUOTA:
        raise ValueError("Unbalanced optimizer step")
    total = 0
    accumulated = None
    for x, mask in batches(spans):
        idx, valid = engine.selection(mask)
        # projected_loss returns a mean. Convert each to its share of the
        # complete update before adding gradients. Unscale and clip only once.
        weight = int(mask.sum()) / LABELS
        loss, grads = gradient(trainer.net, mx.array(x), mx.array(idx), mx.array(valid),
                               mx.array(32.0*weight, mx.float32))
        total = total + loss
        accumulated = (grads if accumulated is None else
                       tree_map(lambda a, b: a+b, accumulated, grads))
        mx.eval(total, accumulated)
    gradients, norm = optim.clip_grad_norm(tree_map(lambda a: a/32.0, accumulated), 1.0)
    mx.eval(total, norm)
    if not math.isfinite(total.item()) or not math.isfinite(norm.item()):
        raise ArithmeticError("Nonfinite gradient or loss")
    trainer.opt.learning_rate = rate
    trainer.opt.update(trainer.net, gradients)
    mx.eval(trainer.net.parameters(), trainer.opt.state)
    return total.item()/32.0


def gradients(net):
    import mlx.nn as nn
    return nn.value_and_grad(net, lambda model, x, i, v, scale:
                             engine.projected_loss(model, x, i, v)*scale)
