"""Single encoder. Refine a question with the evidence it retrieves before choosing an action."""
import mlx.core as mx
import mlx.nn as nn

from model.nano36.network import Encoder as Shared, DIM
from . import features as f


class Encoder(Shared):
    def __init__(self, spec):
        super().__init__(spec)
        self.surface = nn.Linear(f.WIDTH,DIM,bias=False)
        self.follow = nn.Linear(DIM*2,DIM,bias=False)
        self.focus = nn.RMSNorm(DIM)

    def scores(self,ids,shape):
        mask = mx.where(ids != f.prior.PAD, 0., -1e9)
        h = self.embedding(ids)*DIM**.5+self.surface(shape)
        for layer in self.layers:
            h = layer(h,mask[:,None,None,:])
        h = self.norm(h)
        keys, state = self.key(h), h[:,0]
        # The same attention is reused on both retrieval steps. Permit
        # repeated connecting entities here even though final copy is unique.
        context = mask + mx.where(shape[:,:,1]>0,-1e9,0.)
        for _ in range(2):
            scores = (self.query(state)[:,None,:]*keys).sum(-1)*DIM**-.5
            found = (mx.softmax(scores+context,axis=-1)[:,None,:] @ h)[:,0]
            state = self.focus(state + self.follow(mx.concatenate([state,found],axis=-1)))
        spans = (self.query(state)[:,None,:]*keys).sum(-1)*DIM**-.5
        spans = mx.where(shape[:,:,0]>0,spans,-1e6)
        attention = mx.softmax(self.attention(h).transpose(0,2,1)+mask[:,None,:],axis=-1)
        concepts = attention @ h
        slots = [head(concepts[:,i]) for i,head in enumerate(self.outputs)]
        return self.route(state), spans, slots
