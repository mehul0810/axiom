"""Prompt-side transformer adapters, span and structure heads, and decimal cells."""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from model.nano.model import WIDTH
from model.nano.tokenizer import Tokenizer
from model.nano12 import spans
from . import digits,features,layout

DIM = 96
RANK = 32
NOPS = len(digits.OPERATIONS)


class Adapter(nn.Module):
    """A residual bottleneck inside the frozen language transformer."""
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(WIDTH)
        self.down = nn.Linear(WIDTH,RANK,bias=False)
        self.up = nn.Linear(RANK,WIDTH,bias=False)
        self.up.weight = mx.zeros_like(self.up.weight)

    def __call__(self,x):
        h = self.norm(x.astype(mx.float32))
        delta = self.up(nn.gelu(self.down(h)))
        return x + (.01*delta).astype(x.dtype)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter = Adapter()
        self.norm = nn.RMSNorm(WIDTH)
        self.context = nn.Linear(WIDTH,32,bias=False)
        self.words = nn.Embedding(spans.BUCKETS,32)
        self.project = nn.Linear(64+spans.FEATURES,DIM)
        self.convs = [nn.Conv1d(DIM,DIM,5,padding=2) for _ in range(4)]
        self.norms = [nn.LayerNorm(DIM) for _ in self.convs]
        self.attention = [nn.MultiHeadAttention(DIM,4) for _ in range(3)]
        self.pre = [nn.LayerNorm(DIM) for _ in self.attention]
        self.final = nn.LayerNorm(DIM)
        self.route = nn.Linear(2*DIM,len(features.ACTIONS))
        self.ops = nn.Linear(2*DIM,2*NOPS+1)
        self.operands = nn.Linear(DIM,3)
        self.width = nn.Linear(DIM,layout.WIDTH)
        self.end = nn.Linear(DIM,1)
        self.tags = nn.Linear(DIM,layout.ROLES)
        self.length = nn.Linear(DIM,layout.WIDTH)
        self.cells = nn.Embedding(digits.STATES,30)
        self.cells.weight = mx.zeros_like(self.cells.weight)

    def __call__(self,language,tokens,positions,words,flags,mask):
        # Both attention blocks run on the original causal BPE sequence.
        # Only the adapter between them is updated. The unadapted path
        # remains available for every token of the parent language model.
        z = language.embed(tokens).astype(language.dtype)
        z,_ = language.layers[0](z,None)
        z,_ = language.layers[1](self.adapter(z),None)
        z = z[mx.arange(tokens.shape[0])[:,None],positions]
        z = self.context(self.norm(z.astype(mx.float32)))
        x = self.project(mx.concatenate([self.words(words),flags,z],axis=-1))
        valid = mask[...,None]
        for i,(conv,norm) in enumerate(zip(self.convs,self.norms)):
            x = x+nn.gelu(conv(norm(x)*valid))
            if i:
                h = self.pre[i-1](x)
                x = x+self.attention[i-1](h,h,h,mask=mask[:,None,None,:])
        x = self.final(x)
        pooled = mx.concatenate([(x*valid).sum(axis=1)/valid.sum(axis=1),
                                 mx.where(valid,x,-1e4).max(axis=1)],axis=-1)
        mode = self.route(pooled)
        end = mx.where(mask,self.end(x)[:,:,0],-1e4)
        ends = mx.pad(end,[(0,0),(0,layout.WIDTH-1)],constant_values=-1e4)
        idx = mx.arange(words.shape[1])[:,None]+mx.arange(layout.WIDTH)
        joint = (self.width(x)+ends[:,idx]).flatten(1)
        slots = mx.where(flags[:,:,1:2]>0,self.operands(x),-1e4).transpose(0,2,1)
        return mode,joint,self.tags(x),self.length(x),slots,self.ops(pooled)

    def transitions(self):
        logits = self.cells.weight
        digit = mx.where(logits.max(axis=1)>0,logits[:,:10].argmax(axis=1).astype(mx.int32),-1)
        return mx.stack([digit,logits[:,10:].argmax(axis=1).astype(mx.int32)],axis=1).tolist()


def choice(logits,threshold):
    prob = mx.softmax(logits,axis=-1)
    return prob.argmax().item() if prob.max().item()>=threshold else None


def select(text,pieces,outputs,table):
    mode,joint,tags,length,slots,ops = outputs
    action = choice(mode[0],.96)
    if action==features.SPAN:
        pos = choice(joint[0],.50)
        if pos is not None:
            i,n = divmod(pos,layout.WIDTH)
            if i+n<len(pieces):
                return text[pieces[i].start():pieces[i+n].end()]
    if action==features.TYPED:
        actions = mx.stack([tags.argmax(axis=-1),length.argmax(axis=-1)],axis=-1)
        return layout.decode(text,pieces,actions[0,:len(pieces)].tolist())
    if action==features.NUMBER:
        first = choice(ops[0,:NOPS],.75)
        second = choice(ops[0,NOPS:],.75)
        if first is None or second is None:
            return None
        codes = [first] if second==NOPS else [first,second]
        indices = [choice(slots[0,i],.55) for i in range(len(codes)+1)]
        if None in indices or len(set(indices))!=len(indices):
            return None
        raw = [pieces[i][0] for i in indices]
        if any(not x.isascii() or not x.isdigit() or len(x)>3 for x in raw):
            return None
        return digits.predict(table,list(map(int,raw)),[digits.OPERATIONS[i] for i in codes])
    return None


class Decoder(nn.Module):
    def __init__(self,parent,head=None):
        super().__init__()
        self.parent = parent
        self.head = Head() if head is None else head
        self._tok = Tokenizer()
        self._table = None

    def count(self):
        return sum(p.size for _,p in tree_flatten(self.parameters()))

    @property
    def language(self):
        return self.parent.language

    def span(self,text):
        original = self.parent.span(text)
        if original is not None:
            return original
        data = features.encode(self._tok,text)
        if data is None:
            return None
        if self._table is None:
            self._table = self.head.transitions()
        outputs = self.head(self.language,*map(mx.array,features.inputs([data])))
        return select(text,data[0][0],outputs,self._table)
