"""Learned residual outputs of the frozen Nano 1.2 decoder."""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from model.nano12 import spans
from . import values

GENERATE, COPY, TYPED = range(3)
DIM = 80
MIN_ACTION = .97
MIN_SPAN = .45


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(spans.BUCKETS,32)
        self.input = nn.Linear(32+spans.FEATURES,DIM)
        self.layers = [nn.Conv1d(DIM,DIM,5,padding=2) for _ in range(4)]
        self.norms = [nn.LayerNorm(DIM) for _ in self.layers]
        self.attention = [nn.MultiHeadAttention(DIM,4) for _ in range(2)]
        self.context_norm = [nn.LayerNorm(DIM) for _ in self.attention]
        self.norm = nn.LayerNorm(DIM)
        self.gate = nn.Linear(2*DIM,3)
        self.width = nn.Linear(DIM,values.WIDTH)
        self.right = nn.Linear(DIM,1)
        self.tags = nn.Linear(DIM,values.ROLES)
        self.size = nn.Linear(DIM,values.WIDTH)

    def __call__(self,words,flags,mask):
        valid = mask[...,None]
        x = self.input(mx.concatenate([self.words(words),flags],axis=-1))
        for i,(layer,norm) in enumerate(zip(self.layers,self.norms)):
            x = x+nn.gelu(layer(norm(x)*valid))
            if i%2:
                z = self.context_norm[i//2](x)
                x = x+self.attention[i//2](z,z,z,mask=mask[:,None,None,:])
        x = self.norm(x)
        mean = (x*valid).sum(axis=1)/valid.sum(axis=1)
        peak = mx.where(valid,x,-1e4).max(axis=1)
        mode = self.gate(mx.concatenate([mean,peak],axis=-1))
        end = mx.where(mask,self.right(x)[:,:,0],-1e4)
        idx = mx.arange(words.shape[1])[:,None]+mx.arange(values.WIDTH)
        right = mx.pad(end,[(0,0),(0,values.WIDTH-1)],constant_values=-1e4)
        joint = self.width(x)+right[:,idx]
        return mode,joint.flatten(1),self.tags(x),self.size(x)


def choose(text,row,outputs):
    mode,joint,tags,size = outputs
    prob = mx.softmax(mode,axis=-1)[0]
    if prob[COPY].item()>=MIN_ACTION:
        distribution = mx.softmax(joint,axis=-1)[0]
        if distribution.max().item()>=MIN_SPAN:
            i,n = divmod(distribution.argmax().item(),values.WIDTH)
            return text[row[0][i].start():row[0][i+n].end()]
    if prob[TYPED].item()>=MIN_ACTION:
        actions = mx.stack([tags.argmax(axis=-1),size.argmax(axis=-1)],axis=-1)
        # An invalid action has no output. Defer before emitting any tokens.
        return values.decode(text,row[0],actions[0,:len(row[0])].tolist()) or None
    return None


class Decoder(nn.Module):
    """A single self-contained checkpoint. No external model or prompt dispatch."""
    def __init__(self,parent,head=None):
        super().__init__()
        self.parent = parent
        self.residual = Head() if head is None else head

    def count(self):
        return sum(p.size for _,p in tree_flatten(self.parameters()))

    @property
    def language(self):
        return self.parent.language

    def span(self,text):
        original = self.parent.span(text)
        if original is not None:
            return original
        row = spans.features(text)
        if row is None:
            return None
        outputs = self.residual(*map(mx.array,spans.batch([row])))
        return choose(text,row,outputs)
