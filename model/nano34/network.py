"""Shared question, passage and program encoder over a frozen Nano 3.3."""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from model.nano.tokenizer import EOS
from model.nano32.network import DIM, LIMIT
from model.nano33.network import Reader
from .prepare import READ, WRITE, MISSING


class Joint(Reader):
    def __init__(self,symbols):
        super().__init__()
        self._symbols = mx.array(symbols)
        self.write = nn.Linear(DIM,len(symbols))
        self.support = nn.Linear(DIM,4)
        # Refine the original contextual query with another read over the prompt.
        self.context = nn.Linear(DIM,DIM,bias=False)
        self.refine = nn.Linear(2*DIM,DIM)

    def encode(self,ids,weight,keep=None):
        h,boundary,_ = self.features(ids,weight,keep)
        rows = mx.arange(len(ids))
        q = h[rows,boundary]
        mode = self.support(q)
        key = self.key(h)
        index = mx.arange(ids.shape[1])
        valid = (index>=2) & (index<boundary[:,None])
        energy = (key*self.context(q)[:,None,:]).sum(-1)*DIM**-.5
        attention = mx.softmax(mx.where(valid,energy,-1e9),axis=-1)
        evidence = (attention[:,:,None]*h).sum(1)
        final = q+nn.silu(self.refine(mx.concatenate([q,evidence],axis=-1)))
        logits = (key*self.query(final)[:,None,:]).sum(-1)*DIM**-.5
        form = self._surface[ids]
        # Rare words can start with a standalone space followed by an unspaced fragment.
        next_alpha = mx.pad(form[:,1:,3],[(0,0),(0,1)])>0
        spaced = (form[:,:,1]==0) & next_alpha & (index+1<boundary[:,None])
        starts = ((form[:,:,4]>0) | spaced) & (self._features[ids][:,:,0]>0)
        return h,boundary,mode,mx.where(valid & starts,logits,-1e9)

    def objective(self,ids,weight,pos,labels,mask,mode,source,foil,keep):
        h,boundary,gate,logits = self.encode(ids,weight,keep)
        rows = mx.arange(len(ids))
        route = nn.losses.cross_entropy(gate,mode)
        # A pointer labels a whole word, never a fragment or an answer position.
        safe = mx.maximum(source,0)
        pointer = nn.losses.cross_entropy(logits,safe)
        margin = mx.logaddexp(0.,1.+logits[rows,mx.maximum(foil,0)]-logits[rows,safe])
        hidden = h[rows[:,None],pos]
        tokens = nn.losses.cross_entropy(self.write(hidden),labels)
        nll = (tokens*mask).sum(1)/mx.maximum(mask.sum(1),1.)
        return (.55*route+(mode==READ)*(pointer+.3*(foil>=0)*margin)+3.*nll).mean()


def evidence_features(mx,probs,parent_id,parent_conf,word_id):
    """Available before generation. No label, answer suffix or peer output."""
    best = probs.max(-1)
    entropy = -(probs*mx.log(mx.maximum(probs,1e-20))).sum(-1)
    return mx.stack([mx.ones_like(best),best,entropy,parent_conf,parent_id==word_id],axis=-1)


class Decoder:
    def __init__(self,base,symbols,comparison=None):
        self.base = base
        self.update = Joint(symbols)
        self.comparison = mx.array([0.]*5 if comparison is None else comparison,dtype=mx.float32)

    @property
    def embeddings(self):
        return self.base.embeddings

    def __call__(self,ids,cache=None,only_last=False):
        # Remember the parent's first prediction when generating from cache.
        # Chunked prefills may contain both the marker and an answer prefix.
        old,state = self.base(ids,None if cache is None else cache[0],only_last=False)
        tokens = state[0][0][0][-1][2]
        b,t = old.shape[:2]
        start = tokens.shape[1]-t
        last = lambda x: x[:,-1:] if only_last else x
        if start>=LIMIT:
            return last(old),(state,*cache[1:])
        prefix = tokens[:,:LIMIT]
        h,boundary,mode,logits = self.update.encode(prefix,self.embeddings)
        rows = mx.arange(b)
        first = old[rows,mx.clip(boundary-start,0,t-1)]
        top,confidence = first.argmax(-1),mx.exp(first.max(-1))
        if cache is not None:
            top = mx.where(boundary<start,cache[1],top)
            confidence = mx.where(boundary<start,cache[2],confidence)
        saved = (state,top,confidence)
        if only_last:
            old = last(old)
            start += t-1
            if start>=LIMIT:
                return old,saved
        size = prefix.shape[1]-start
        pos = mx.arange(start,start+size)
        gap = pos[None,:]-boundary[:,None]
        enabled = (gap>=0) & (boundary[:,None]>=2)
        parent = old[:,:size]
        intent = mx.softmax(mode,axis=-1)
        probs = mx.softmax(logits,axis=-1)
        source = probs.argmax(-1)
        initial = prefix[rows,source]
        features = evidence_features(mx,probs,top,confidence,initial)
        preference = (features*self.comparison).sum(-1)
        # A word is one span even when it splits into several BPE pieces.
        continuation = self.update._surface[prefix][:,:,3]>0
        index = mx.arange(prefix.shape[1])
        stop = mx.where((index>source[:,None]) & ~continuation,index,prefix.shape[1]).min(1)
        loc = source[:,None]+mx.maximum(gap,0)
        value = prefix[rows[:,None],mx.minimum(loc,prefix.shape[1]-1)]
        copied = mx.where(loc<mx.minimum(stop,boundary)[:,None],value,EOS)
        use = (intent[:,READ]>.98) & (preference>0.) & (probs.max(-1)>.32)
        # Preserve a confident parent program start. Other coding requests
        # must have clear support from the learned instruction classifier.
        letters = self.update._symbols
        score = self.update.write(h[:,start:start+size])
        proposed = mx.softmax(score,axis=-1)
        at_start = letters[self.update.write(h[rows,boundary]).argmax(-1)]
        preserve = (top==at_start) & (confidence>.80)
        compose = ((intent[:,WRITE]>.99) & ~preserve) | (intent[:,MISSING]>.99)
        votes = mx.zeros_like(parent).at[:,:,letters].add(proposed)
        votes = mx.where(use[:,None,None],(mx.arange(parent.shape[-1])==copied[:,:,None]),votes)
        gate = (enabled & (use | compose)[:,None])[:,:,None]
        mixed = mx.log(mx.maximum(.02*mx.exp(parent)+.98*votes,1e-30))
        result = mx.where(gate,mixed,parent)
        if size<old.shape[1]:
            result = mx.concatenate([result,old[:,size:]],axis=1)
        return result,saved

    def counts(self):
        added = sum(v.size for _,v in tree_flatten(self.update.trainable_parameters()))
        return dict(total=self.base.counts()["total"]+added+5,trained=added+5)
