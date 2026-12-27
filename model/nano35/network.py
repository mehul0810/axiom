"""Masked word pretraining, extractive supervision and causal program generation."""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from model.nano32.network import DIM, Layer
from . import features as f


class Joint(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.size = len(spec["vocab"])+f.OFFSET
        letters = len(spec["symbols"])+1
        self.embedding = nn.Embedding(self.size+letters, DIM)
        self.surface = nn.Linear(f.WIDTH, DIM, bias=False)
        self.layers = [Layer() for _ in range(5)]
        self.norm = nn.RMSNorm(DIM)
        self.route = nn.Linear(DIM, 3)
        self.query = nn.Linear(DIM, DIM)
        self.key = nn.Linear(DIM, DIM)
        self.write = nn.Linear(DIM, letters)

    def hidden(self, ids, shape=None, cut=None):
        h = self.embedding(ids)*DIM**.5
        valid = (ids != f.PAD)[:,None,None,:]
        if shape is not None:
            h = h+self.surface(shape)
            index = mx.arange(ids.shape[1])
            visible = (index < cut[:,None])[:,None,None,:] | (index[None,:] <= index[:,None])
            valid = valid & visible
        mask = mx.where(valid, 0., -1e9)
        for layer in self.layers:
            h = layer(h, mask)
        return self.norm(h)

    def scores(self, h, shape):
        anchor = h[:,0]
        energy = (self.key(h)*self.query(anchor)[:,None,:]).sum(-1)*DIM**-.5
        return self.route(anchor), mx.where(shape[:,:,0] > 0, energy, -1e6)

    def objective(self, ids, *args):
        if len(args) == 2:
            where, labels = args
            h = self.hidden(ids)[mx.arange(len(ids))[:,None],where]
            logits = self.embedding.as_linear(h)[:,:,:self.size]
            loss = nn.losses.cross_entropy(logits, labels)
            return (loss*(labels > 0)).sum()/mx.maximum(1., (labels > 0).sum())
        shape, cuts, modes, targets, labels = args
        h = self.hidden(ids, shape, cuts)
        routes, spans = self.scores(h, shape)
        route = nn.losses.cross_entropy(routes, modes)
        read = nn.losses.cross_entropy(spans, targets)
        tokens = nn.losses.cross_entropy(self.write(h), mx.maximum(labels, 0))
        code = (tokens*(labels >= 0)).sum(1)/mx.maximum(1., (labels >= 0).sum(1))
        return (route + mx.where(modes == f.READ, read, 0.) + 6.*code).mean()

    def count(self):
        return sum(w.size for _, w in tree_flatten(self.trainable_parameters()))
