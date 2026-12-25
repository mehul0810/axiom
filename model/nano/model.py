"""Axiom 1.7 dense causal Transformer. All trainable parameters start here."""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

import json
from pathlib import Path
VOCAB,WIDTH,HEADS,KV,LAYERS,HIDDEN=json.loads(Path(__file__).with_name("config.json").read_text())
CONTEXT=2048
KV_WIDTH=WIDTH*KV//HEADS

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre=nn.RMSNorm(WIDTH)
        self.mid=nn.RMSNorm(WIDTH)
        self.qkv=nn.Linear(WIDTH,WIDTH+2*KV_WIDTH,bias=False)
        self.out=nn.Linear(WIDTH,WIDTH,bias=False)
        self.gate=nn.Linear(WIDTH,2*HIDDEN,bias=False)
        self.down=nn.Linear(HIDDEN,WIDTH,bias=False)
        self.rope=nn.RoPE(WIDTH//HEADS)
        for proj in (self.out,self.down):
            proj.weight=proj.weight/(2*LAYERS)**.5

    def __call__(self,x,past):
        b,t,d=x.shape
        u=self.pre(x).astype(x.dtype) @ self.qkv.weight.astype(x.dtype).T
        q,k,v=[z.reshape(b,t,-1,WIDTH//HEADS).transpose(0,2,1,3) for z in mx.split(u,[WIDTH,WIDTH+KV_WIDTH],-1)]
        offset=0 if past is None else past[0].shape[2]
        q,k=self.rope(q,offset=offset),self.rope(k,offset=offset)
        if past is not None:
            k,v=[mx.concatenate([h,a],axis=2) for h,a in zip(past,(k,v))]
        z=mx.fast.scaled_dot_product_attention(q,k,v,scale=(d//HEADS)**-.5,mask='causal' if t>1 else None)
        x=x+z.transpose(0,2,1,3).reshape(b,t,d) @ self.out.weight.astype(x.dtype).T
        a,b=mx.split(self.mid(x).astype(x.dtype) @ self.gate.weight.astype(x.dtype).T,2,axis=-1)
        x=x+(nn.silu(a)*b) @ self.down.weight.astype(x.dtype).T
        return x,(k,v)

class Recall(nn.Module):
    """Read compressed states of completed spans at layer six.

    Queries at position i can only use slots ending strictly before i.
    A learned null competes with memory even on the first span.
    """
    stride=16
    dim=128
    def __init__(self):
        super().__init__()
        self.norm=nn.RMSNorm(WIDTH)
        self.query=nn.Linear(WIDTH,self.dim,bias=False)
        self.kv=nn.Linear(WIDTH,self.dim*2,bias=False)
        self.output=nn.Linear(self.dim,WIDTH,bias=False)
        self.gate=mx.array([-2.])
        self.null=mx.random.normal((1,1,2*self.dim))*.02

    def __call__(self,x,past,offset):
        b,t,d=x.shape
        norm=self.norm(x).astype(x.dtype)
        q=norm@self.query.weight.astype(x.dtype).T
        # The final state in a span has already seen all earlier states.
        start=self.stride-1-offset%self.stride
        memory=mx.broadcast_to(self.null.astype(x.dtype),(b,1,2*self.dim)) if past is None else past
        if start<t:
            slots=norm[:,start::self.stride]@self.kv.weight.astype(x.dtype).T
            memory=mx.concatenate([memory,slots],axis=1)
        k,v=mx.split(memory,2,axis=-1)
        available=mx.arange(memory.shape[1])*self.stride
        mask=available[None,:]<=mx.arange(offset,offset+t)[:,None]
        logits=(q@k.swapaxes(1,2))*(self.dim**-.5)
        read=mx.softmax(mx.where(mask,logits,-1e4),axis=-1)@v
        z=read@self.output.weight.astype(x.dtype).T
        return x+mx.sigmoid(self.gate).astype(x.dtype)*z,memory

class Decoder(nn.Module):
    def __init__(self,precision='fp16'):
        super().__init__()
        self.dtype={'fp16':mx.float16,'fp32':mx.float32,'bf16':mx.bfloat16}[precision]
        self.embed=nn.Embedding(VOCAB,WIDTH)
        self.embed.weight=mx.random.normal((VOCAB,WIDTH))*.02
        self.recall=Recall()
        self.layers=[Block() for _ in range(LAYERS)]
        self.norm=nn.RMSNorm(WIDTH)
    def hidden(self,ids,cache=None,only_last=False):
        x=self.embed(ids).astype(self.dtype)
        states=[]
        offset=0 if cache is None else cache[0][0].shape[2]
        if offset+ids.shape[1]>CONTEXT: raise ValueError("Context exceeds 2048 tokens")
        for i,layer in enumerate(self.layers):
            x,kv=layer(x,None if cache is None else cache[i])
            states.append(kv)
            if i==LAYERS//2-1:
                x,memory=self.recall(x,None if cache is None else cache[-1],offset)
        states.append(memory)
        if only_last: x=x[:,-1:]
        return self.norm(x).astype(self.dtype),states

    def __call__(self,ids,cache=None,only_last=False):
        x,states=self.hidden(ids,cache,only_last)
        return x @ self.embed.weight.astype(self.dtype).T,states
    def count(self): return sum(p.size for _,p in tree_flatten(self.parameters()))

def loss(net,tokens):
    logits,_=net(tokens[:,:-1])
    return nn.losses.cross_entropy(logits.astype(mx.float32),tokens[:,1:]).mean()
