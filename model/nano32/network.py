"""Prefix attention and source supervision over the frozen 3.1 token distribution."""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from model.nano.model import WIDTH
from model.nano.tokenizer import ASSISTANT, BOS, Tokenizer

DIM, HEADS, LIMIT = 128, 4, 256


def lexical():
    """Task-independent surface and case-insensitive token identities."""
    tok = Tokenizer()
    keys, features, groups = [], [], {}
    for i in range(len(tok.ids)+4):
        raw = tok.decode([i])
        word = raw.strip()
        group = groups.setdefault(word.casefold(), len(groups)+1)
        keys.append(group if word.isalnum() else 0)
        features.append([raw.startswith(" "),word.isalpha(),word.istitle(),word.isupper(),
                         word.islower(),word.isdigit(),"\n" in raw,word in (".","!","?",";"),
                         word==",",word==":",i==ASSISTANT,i==BOS])
    return mx.array(keys),mx.array(features,dtype=mx.float32)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre, self.mid = nn.RMSNorm(DIM),nn.RMSNorm(DIM)
        self.qkv = nn.Linear(DIM,3*DIM,bias=False)
        self.out = nn.Linear(DIM,DIM,bias=False)
        self.up = nn.Linear(DIM,3*DIM,bias=False)
        self.down = nn.Linear(3*DIM,DIM,bias=False)
        self.rope = nn.RoPE(DIM//HEADS,base=1000)

    def __call__(self,x,mask):
        b,t,d = x.shape
        q,k,v = [a.reshape(b,t,HEADS,d//HEADS).transpose(0,2,1,3)
                 for a in mx.split(self.qkv(self.pre(x)),3,-1)]
        h = mx.fast.scaled_dot_product_attention(self.rope(q),self.rope(k),v,
                                                  scale=(d//HEADS)**-.5,mask=mask)
        x = x+self.out(h.transpose(0,2,1,3).reshape(b,t,d))
        return x+self.down(nn.silu(self.up(self.mid(x))))


class Update(nn.Module):
    def __init__(self,symbols):
        super().__init__()
        self._keys,self._features = lexical()
        self._symbols = mx.array(symbols)
        self.norm = nn.RMSNorm(WIDTH)
        self.embed = nn.Linear(WIDTH,DIM,bias=False)
        self.shape_proj = nn.Linear(15,DIM,bias=False)
        self.layers = [Layer() for _ in range(4)]
        self.final = nn.RMSNorm(DIM)
        self.query,self.key = [nn.Linear(DIM,DIM,bias=False) for _ in range(2)]
        self.write = nn.Linear(DIM,len(symbols))
        self.support = nn.Linear(DIM,1)

    def features(self,ids,weight):
        b,t = ids.shape
        boundary = (ids==ASSISTANT).astype(mx.int32).argmax(-1)
        index = mx.arange(t)
        prefix = index<=boundary[:,None]
        visible = (index[None,:]<=index[:,None]) | prefix[:,None,:]
        # Features of prompt tokens never use answers, including during teacher forcing.
        keys = self._keys[ids]
        form = self._features[ids]
        matches = (keys[:,:,None]==keys[:,None,:]) & prefix[:,None,:] & (keys[:,:,None]!=0)
        count = mx.minimum(matches.sum(-1),3).astype(mx.float32)
        repeats = (count==2) & prefix
        segments = mx.cumsum(form[:,:,7]+form[:,:,6],axis=-1)
        nearby = (segments[:,:,None]==segments[:,None,:]) & repeats[:,None,:]
        extra = mx.stack([count,nearby.any(-1),prefix],axis=-1)
        x = self.embed(self.norm(weight[ids].astype(mx.float32)))
        x = x+self.shape_proj(mx.concatenate([form,extra],axis=-1))
        mask = mx.where(visible[:,None],0.,-1e9)
        for layer in self.layers:
            x = layer(x,mask)
        h = self.final(x)
        score = self.support(h[mx.arange(b),boundary])[:,0]
        return h,boundary,score

    def logits(self,h,boundary,pos):
        selected = h[mx.arange(len(h))[:,None],pos]
        pointer = (self.query(selected) @ self.key(h).swapaxes(1,2))*DIM**-.5
        source = mx.arange(h.shape[1])
        valid = (source>=2) & (source<boundary[:,None,None])
        return mx.concatenate([self.write(selected),mx.where(valid,pointer,-1e9)],axis=-1)

    def objective(self,ids,weight,pos,labels,mask,learn):
        h,boundary,score = self.features(ids,weight)
        loss = nn.losses.cross_entropy(self.logits(h,boundary,pos),labels)
        nll = (loss*mask).sum(1)/mx.maximum(mask.sum(1),1.)
        # The negative margin also bounds KL from the prior via -log(1-g).
        penalty = mx.where(learn>0,mx.logaddexp(0.,12.-score),mx.logaddexp(0.,score+8.))
        return (nll+.15*penalty).mean()


class Decoder:
    def __init__(self,base,symbols):
        self.base = base
        self.update = Update(symbols)

    def __call__(self,ids,cache=None,only_last=False):
        old,state = self.base(ids,None if cache is None else cache[0],only_last=only_last)
        # Reuse the parent's complete token cache. The parent alone handles long contexts.
        tokens = state[0][-1][2]
        b,t = old.shape[:2]
        start = tokens.shape[1]-t
        if start>=LIMIT:
            return old,(state,)
        prompt = tokens[:,:LIMIT]
        h,boundary,score = self.update.features(prompt,self.base.base.embed.weight)
        positions = mx.arange(start,prompt.shape[1])
        pos = mx.broadcast_to(positions[None,:],(b,len(positions)))
        p = mx.softmax(self.update.logits(h,boundary,pos),axis=-1)
        syms = mx.broadcast_to(self.update._symbols[None,:],(b,len(self.update._symbols)))
        targets = mx.concatenate([syms,prompt],axis=1)
        original = old[:,:len(positions)]
        votes = mx.zeros_like(original).at[mx.arange(b)[:,None,None],mx.arange(len(positions))[None,:,None],
                                           targets[:,None,:]].add(p)
        active = (boundary[:,None]>=2) & (pos>=boundary[:,None])
        strength = mx.sigmoid(score)*mx.clip((score-6.)/4.,0.,1.)
        g = (strength[:,None]*active)[...,None]
        blend = (1.-g)*mx.exp(original)+g*votes
        updated = mx.where(g>0,mx.log(mx.maximum(blend,1e-30)),original)
        if len(positions)<t:
            updated = mx.concatenate([updated,old[:,len(positions):]],axis=1)
        return updated,(state,)

    def counts(self):
        added = sum(v.size for _,v in tree_flatten(self.update.trainable_parameters()))
        return dict(total=self.base.counts()["total"]+added, trained=added)
