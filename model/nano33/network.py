"""Contrastive source supervision for a single-word correction over frozen Nano 3.2r."""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from model.nano.tokenizer import ASSISTANT,EOS,Tokenizer
from model.nano32.network import Update as Prefix, DIM,LIMIT


def lexical():
    """Surface features only, independent of the task vocabulary or test prompts."""
    tok = Tokenizer()
    table = []
    for i in range(len(tok.ids)+4):
        text = tok.decode([i])
        word = text.strip()
        table.append([float("?" in text),min(len(word),8)/8.,
                      float(word.isalpha() and len(word)>=3),
                      float(text.isalpha()),float(word.isalpha())])
    return mx.array(table)


class Reader(Prefix):
    def __init__(self):
        super().__init__([EOS])
        self._surface = lexical()
        self.shape_proj = nn.Linear(23,DIM,bias=False)

    def features(self,ids,weight,keep=None):
        batch,length = ids.shape
        boundary = (ids==ASSISTANT).astype(mx.int32).argmax(-1)
        index = mx.arange(length)
        prefix = index<=boundary[:,None]
        visible = (index[None,:]<=index[:,None]) | prefix[:,None,:]
        form = self._features[ids]
        shape = self._surface[ids]
        # Final punctuation belongs to the sentence that precedes it. Question links
        # are always computed from the prompt, never the teacher-forced answer.
        ends = form[:,:,7]+form[:,:,6]
        segment = mx.cumsum(ends,axis=-1)-ends
        same = (segment[:,:,None]==segment[:,None,:]) & prefix[:,None,:]
        question = (same & (shape[:,None,:,0]>0)).any(-1) & prefix
        keys = self._keys[ids]
        matches = (keys[:,:,None]==keys[:,None,:]) & prefix[:,None,:] & (keys[:,:,None]!=0)
        count = mx.minimum(matches.sum(-1),4).astype(mx.float32)
        linked = (matches & (question[:,:,None]!=question[:,None,:])).any(-1) & prefix
        nearby = (same & linked[:,None,:] & (shape[:,None,:,2]>0)).sum(-1)
        extra = mx.stack([count,prefix,question,linked,mx.minimum(nearby,4),
                          (same & (count[:,None,:]==2)).any(-1)],axis=-1)
        x = self.embed(self.norm(weight[ids].astype(mx.float32)))
        if keep is not None:
            x = x*keep[...,None]
        x = x+self.shape_proj(mx.concatenate([form,shape,extra],axis=-1))
        mask = mx.where(visible[:,None],0.,-1e9)
        for layer in self.layers:
            x = layer(x,mask)
        h = self.final(x)
        return h,boundary,self.support(h[mx.arange(batch),boundary])[:,0]

    def objective(self,ids,weight,pos,labels,mask,learn,foil,keep):
        h,boundary,score = self.features(ids,weight,keep)
        logits = self.logits(h,boundary,pos)
        loss = nn.losses.cross_entropy(logits,labels)
        nll = (loss*mask).sum(1)/mx.maximum(mask.sum(1),1.)
        # The alternative is a real answer to the other question or swapped story.
        rows = mx.arange(len(ids))
        target = logits[rows,0,labels[:,0]]
        rival = logits[rows,0,foil]
        margin = mx.logaddexp(0.,2.+rival-target)
        intent = mx.where(learn>0,mx.logaddexp(0.,12.-score),mx.logaddexp(0.,score+10.))
        return (nll+.4*learn*margin+.2*intent).mean()


def eligible(mx,ids,boundary,positions,top,surface):
    """Leave copyable starts, word continuations and nonempty stops intact."""
    prompt = (mx.arange(ids.shape[1])[None,:]<boundary[:,None]) & (mx.arange(ids.shape[1])>=2)
    in_prompt = ((ids[:,None,:]==top[:,:,None]) & prompt[:,None,:]).any(-1)
    word = surface[top]
    first = positions==boundary[:,None]
    supported = mx.where(first,in_prompt & (word[:,:,4]>0),
                         (top==EOS) | (in_prompt & (word[:,:,3]>0)))
    return (boundary[:,None]>=2) & (positions>=boundary[:,None]) & ~supported


class Decoder:
    def __init__(self,base):
        self.base = base
        self.update = Reader()

    @property
    def embeddings(self):
        return self.base.base.base.embed.weight

    def __call__(self,ids,cache=None,only_last=False):
        old,state = self.base(ids,None if cache is None else cache[0],only_last=only_last)
        tokens = state[0][0][-1][2]
        b,t = old.shape[:2]
        start = tokens.shape[1]-t
        if start>=LIMIT:
            return old,(state,)
        prompt = tokens[:,:LIMIT]
        h,boundary,score = self.update.features(prompt,self.embeddings)
        size = prompt.shape[1]-start
        pos = mx.broadcast_to(mx.arange(start,start+size)[None,:],(b,size))
        original = old[:,:size]
        top = original.argmax(-1)
        allow = eligible(mx,prompt,boundary,pos,top,self.update._surface)
        p = mx.softmax(self.update.logits(h,boundary,pos),axis=-1)
        targets = mx.concatenate([mx.full((b,1),EOS,dtype=mx.int32),prompt],axis=1)
        votes = mx.zeros_like(original).at[mx.arange(b)[:,None,None],mx.arange(size)[None,:,None],
                                           targets[:,None,:]].add(p)
        # Both intent and source evidence are needed. Scores below the margins
        # leave the original distribution bit-identical, including on prose.
        strength = mx.sigmoid(score)*mx.clip((score-6.)/4.,0.,1.)
        evidence = mx.clip((votes.max(-1)-.35)/.35,0.,1.)
        g = (strength[:,None]*allow*evidence)[...,None]
        blend = (1.-g)*mx.exp(original)+g*votes
        updated = mx.where(g>0,mx.log(mx.maximum(blend,1e-30)),original)
        if size<t:
            updated = mx.concatenate([updated,old[:,size:]],axis=1)
        return updated,(state,)

    def counts(self):
        added = sum(v.size for _,v in tree_flatten(self.update.trainable_parameters()))
        return dict(total=self.base.counts()["total"]+added,trained=added)
