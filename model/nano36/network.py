"""Shared language, abstention, routing and factorized program encoder."""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from model.nano32.network import DIM, Layer
from .embedding import DenseLookup
from . import features as f


class Encoder(nn.Module):
    def __init__(self,spec):
        super().__init__()
        vocab = len(spec["vocab"])+f.prior.OFFSET
        if vocab > 1024+f.prior.OFFSET:
            raise ValueError("Dense training vocabulary exceeds budget")
        self.embedding = DenseLookup(vocab,DIM)
        self.surface = nn.Linear(f.WIDTH,DIM,bias=False)
        self.layers = [Layer() for _ in range(4)]
        self.norm = nn.RMSNorm(DIM)
        self.route = nn.Linear(DIM,4)
        self.query = nn.Linear(DIM,DIM)
        self.key = nn.Linear(DIM,DIM)
        self.attention = nn.Linear(DIM,f.SLOTS)
        self.outputs = [nn.Linear(DIM,len(column)) for column in spec["slots"]]

    def scores(self,ids,shape):
        mask = mx.where(ids != f.prior.PAD, 0., -1e9)
        h = self.embedding(ids)*DIM**.5+self.surface(shape)
        for layer in self.layers:
            h = layer(h,mask[:,None,None,:])
        h = self.norm(h)
        cls = h[:,0]
        span = (self.query(cls)[:,None,:]*self.key(h)).sum(-1)*DIM**-.5
        spans = mx.where(shape[:,:,0] > 0,span,-1e6)
        attention = mx.softmax(self.attention(h).transpose(0,2,1)+mask[:,None,:],axis=-1)
        concepts = attention @ h
        return self.route(cls),spans,[head(concepts[:,i]) for i,head in enumerate(self.outputs)]

    def objective(self,ids,shape,labels):
        routes, spans, slots = self.scores(ids,shape)
        ce = nn.losses.cross_entropy
        modes = labels[:,0]
        answer = ce(spans,labels[:,1])
        program = sum(ce(pred,labels[:,i+2]) for i,pred in enumerate(slots))
        return (ce(routes,modes)+mx.where(modes==f.READ,answer,0.)+
                mx.where(modes==f.PROGRAM,program,0.)).mean()

    def count(self):
        return sum(x.size for _,x in tree_flatten(self.trainable_parameters()))
