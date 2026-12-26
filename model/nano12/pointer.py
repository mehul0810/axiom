"""Native span output for Nano. The original decoder supplies vocabulary actions."""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from . import spans

WIDTH = 64
# Conservative odds for replacing generation with an entire span.
MIN_COPY = .98
MIN_BOUNDARY = .45


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(spans.BUCKETS,24)
        self.project = nn.Linear(24+spans.FEATURES,WIDTH)
        self.convs = [nn.Conv1d(WIDTH,WIDTH,5,padding=2) for _ in range(4)]
        self.norms = [nn.LayerNorm(WIDTH) for _ in self.convs]
        self.context = nn.MultiHeadAttention(WIDTH,4)
        self.norm = nn.LayerNorm(WIDTH)
        self.boundaries = nn.Linear(WIDTH,2)
        self.gate = nn.Linear(WIDTH*2,1)

    def __call__(self, words, flags, mask):
        valid = mask[...,None]
        x = self.project(mx.concatenate([self.words(words),flags],axis=-1))
        for i,(conv,norm) in enumerate(zip(self.convs,self.norms)):
            x = x + nn.gelu(conv(norm(x)*valid))
            if i==1:
                # Attention is bidirectional over the user message only.
                z = self.norm(x)
                x = x + self.context(z,z,z,mask=mask[:,None,None,:])
        x = self.norm(x)
        mean = (x*valid).sum(axis=1)/valid.sum(axis=1)
        peak = mx.where(valid,x,-1e4).max(axis=1)
        gate = self.gate(mx.concatenate([mean,peak],axis=-1))[:,0]
        edges = mx.where(valid,self.boundaries(x),-1e4)
        return gate,edges[:,:,0],edges[:,:,1]


def decision(logits):
    gate,left,right = logits
    a,b = mx.softmax(left,axis=-1),mx.softmax(right,axis=-1)
    start,end = a.argmax(axis=-1).astype(mx.int32),b.argmax(axis=-1).astype(mx.int32)
    copy = ((mx.sigmoid(gate)>=MIN_COPY) & (start<=end)
            & (mx.minimum(a.max(axis=-1),b.max(axis=-1))>=MIN_BOUNDARY))
    return mx.stack([mx.where(copy,start,-1),mx.where(copy,end,-1)],axis=-1)


class Decoder(nn.Module):
    """One checkpoint with a vocabulary decoder and a prompt-span prediction head."""
    def __init__(self, language, head=None):
        super().__init__()
        self.language = language
        self.pointer = Head() if head is None else head

    def count(self):
        return sum(p.size for _,p in tree_flatten(self.parameters()))

    def __call__(self, *args, **kwargs):
        return self.language(*args, **kwargs)

    def span(self,text):
        row = spans.features(text)
        if row is None:
            return None
        start,end = decision(self.pointer(*map(mx.array,spans.batch([row]))))[0].tolist()
        if start<0:
            return None
        return text[row[0][start].start():row[0][end].end()]
