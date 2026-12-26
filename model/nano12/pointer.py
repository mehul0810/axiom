"""Native span output for Nano. The original decoder supplies vocabulary actions."""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from . import spans

WIDTH = 64
# Conservative odds for replacing generation with an entire span.
MIN_COPY = .98
MAX_WORDS = 16
MIN_SPAN = .40


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(spans.BUCKETS,24)
        self.project = nn.Linear(24+spans.FEATURES,WIDTH)
        self.convs = [nn.Conv1d(WIDTH,WIDTH,5,padding=2) for _ in range(4)]
        self.norms = [nn.LayerNorm(WIDTH) for _ in self.convs]
        self.context = nn.MultiHeadAttention(WIDTH,4)
        self.norm = nn.LayerNorm(WIDTH)
        self.lengths = nn.Linear(WIDTH,MAX_WORDS)
        self.end = nn.Linear(WIDTH,1)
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
        # One joint distribution over (start, length) excludes inverted
        # boundaries and spans extending into right padding.
        ends = mx.arange(words.shape[1])[:,None]+mx.arange(MAX_WORDS)
        end_logits = mx.where(mask,self.end(x)[:,:,0],-1e4)
        end_logits = mx.pad(end_logits,[(0,0),(0,MAX_WORDS-1)],constant_values=-1e4)
        return gate,(self.lengths(x)+end_logits[:,ends]).flatten(1)


def decision(logits):
    gate,scores = logits
    choice = scores.argmax(axis=-1).astype(mx.int32)
    start = choice//MAX_WORDS
    end = start+choice%MAX_WORDS
    copy = (mx.sigmoid(gate)>=MIN_COPY) & (mx.softmax(scores,axis=-1).max(axis=-1)>=MIN_SPAN)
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
