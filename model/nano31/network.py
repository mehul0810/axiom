"""A sparse residual over the immutable Nano 3.0 distribution."""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from model.nano.model import WIDTH
from model.nano.tokenizer import ASSISTANT, EOS, Tokenizer
from model.nano30.network import Output, projection


def numbers():
    """Fixed, task-independent ordinal features for existing decimal tokens."""
    import math
    tokens = Tokenizer()
    table = [[0.]*9 for _ in range(len(tokens.ids)+4)]
    for i in tokens.ids:
        word = tokens.decode([i]).strip()
        if word.isascii() and word.isdigit():
            value = int(word)
            table[i] = [math.log1p(value)] + [
                fn(value / scale) for scale in (1, 2, 4, 8) for fn in (math.sin, math.cos)]
    return mx.array(table)


class Update(nn.Module):
    """Learn both the correction and its strength from the shared hidden states."""
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(WIDTH)
        self.lexical = nn.RMSNorm(WIDTH)
        self.context = nn.Linear(WIDTH, 128, bias=False)
        self.pool = nn.Linear(WIDTH, 128, bias=False)
        self.strength = nn.Linear(256, 1)
        self.ordinal = nn.Linear(9, WIDTH, bias=False)
        self._numbers = numbers()
        self.output = Output()

    def features(self, z, ids, weight, past=None):
        h = self.norm(z).astype(z.dtype)
        words = self.lexical(weight[ids]).astype(z.dtype)
        # Accumulate evidence at the prompt boundary only. Nothing after the
        # assistant marker can alter the strength assigned to this answer.
        pooled = mx.cumsum(nn.silu(projection(self.pool, words)).astype(mx.float32), axis=1)
        offset = 0
        if past is not None:
            pooled = pooled + past[1]
            offset = past[0][2].shape[1]
        length = 1 + offset + mx.arange(ids.shape[1])
        context = projection(self.context, h).astype(mx.float32)
        support = self.strength(mx.concatenate([nn.silu(context),
                                pooled/mx.sqrt(length[None,:,None])], axis=-1))
        score = mx.cumsum(mx.where((ids==ASSISTANT)[...,None],support,0.), axis=1)
        if past is not None:
            score = score + past[2]
        value = self.ordinal(self._numbers[ids]).astype(z.dtype)
        new, mem = self.output.features(z+value, ids, None if past is None else past[0])
        return new, score, (mem, pooled[:, -1:], score[:, -1:])

    def objective(self, z, ids, weight, pos, y, valid, source, learn):
        new, strength, cache = self.features(z, ids, weight)
        index = mx.arange(len(ids))[:,None]
        lm, copy = self.output.distributions(new[index, pos], pos, cache[0], weight)
        gen = mx.take_along_axis(lm, y[...,None], axis=-1)[...,0]
        copied = (copy * (ids[:,None,:]==y[...,None])).sum(-1)
        nll = -mx.log(mx.maximum(gen+copied, 1e-30))
        loss = (nll*valid).sum(1)/valid.sum(1)
        # A separate position loss distinguishes repeated partial words.
        span = source[:,None]+mx.arange(pos.shape[1])[None,:]
        observed = mx.take_along_axis(copy, mx.clip(span,0,ids.shape[1]-1)[...,None], axis=-1)[...,0]
        mask = valid * (source[:,None]>=0) * (y!=EOS)
        evidence = -(mx.log(mx.maximum(observed,1e-12))*mask).sum(1)/mx.maximum(mask.sum(1),1.)
        score = strength[mx.arange(len(ids)), pos[:,0], 0]
        # Penalize changing the old distribution without caching 16K-way logits.
        # For P'=(1-g)P+gQ, KL(P || P') <= -log(1-g). For the training
        # sigmoid gate this is softplus(score). Add a margin to protect replay.
        preserve = mx.logaddexp(0., score+4.)
        expand = mx.logaddexp(0., 9.-score)
        penalty = mx.where(learn>0,expand,preserve)
        return (learn*(loss+.5*evidence)+.15*penalty).mean()


class Decoder:
    def __init__(self, base):
        self.base = base
        self.update = Update()
        self.full = False

    def __call__(self, ids, cache=None, only_last=False):
        z, state = self.base.hidden(ids, None if cache is None else cache[0])
        weight = self.base.embed.weight.astype(self.base.dtype)
        new, score, updated = self.update.features(z, ids, weight, None if cache is None else cache[1])
        if only_last:
            z, new, score = (v[:, -1:] for v in (z,new,score))
        tokens = state[-1][2]
        b, t = z.shape[:2]
        pos = mx.arange(tokens.shape[1]-t, tokens.shape[1])[None, :]
        lm, copy = self.base.tail.output.distributions(z, pos, state[-1], weight)
        change, point = self.update.output.distributions(new, pos, updated[0], weight)
        # Compact support makes predictions exactly unchanged at low confidence.
        gate = mx.ones_like(score) if self.full else mx.sigmoid(score)*mx.clip((score-4.)/4., 0., 1.)
        scores = lm*(1.-gate) + change*gate
        attention = copy*(1.-gate) + point*gate
        probs = scores.at[mx.arange(b)[:,None,None],mx.arange(t)[None,:,None],
                          tokens[:,None,:]].add(attention)
        return mx.log(mx.maximum(probs,1e-30)), (state,updated)

    def counts(self):
        added = sum(v.size for _,v in tree_flatten(self.update.trainable_parameters()))
        return dict(total=self.base.counts()["total"]+added, trained=added)
