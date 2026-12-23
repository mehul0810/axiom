"""Decoder with a trainable cross-attentive span distribution and write classifier."""
from paths17 import *
import json
import mlx.core as mx
import mlx.nn as nn
from checkpoint import digest
from model import Decoder,WIDTH,CONTEXT
from tokenizer import Tokenizer,BOS,USER,ASSISTANT
def hidden(net,ids): return net.hidden(ids)

class Grounding(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(WIDTH,96)
        self.query=nn.Linear(96,64)
        self.key=nn.Linear(96,64)
        self.value=nn.Linear(96,64)
        self.join=nn.Linear(96+64+1,96)
        self.mix=nn.Conv1d(96,96,5,padding=2)
        self.span=nn.Linear(96,2)
        self.write=nn.Sequential(nn.Linear(192,64),nn.GELU(),nn.Linear(64,2))

    def __call__(self,h,ids):
        # Passage precedes the user question. BOS acts as the no-evidence slot.
        u=mx.cumsum((ids==USER).astype(mx.int32),axis=1)>0
        qmask=u & (mx.cumsum((ids==ASSISTANT).astype(mx.int32),axis=1)==0)
        x=nn.gelu(self.project(h.astype(mx.float32)))
        att=(self.query(x)@self.key(x).swapaxes(1,2))/8
        weights=mx.softmax(mx.where(qmask[:,None,:],att,-1e5),axis=-1)
        match=((ids[:,:,None]==ids[:,None,:])&qmask[:,None,:]).any(-1,keepdims=True)
        joined=nn.gelu(self.join(mx.concatenate([x,weights@self.value(x),match.astype(mx.float32)],-1)))
        passage=joined*(~u)[:,:,None]
        logits=self.span(passage+nn.gelu(self.mix(passage)))
        scores=mx.where(u[:,:,None],-1e5,logits).swapaxes(1,2)
        pooled=(x*qmask[:,:,None]).sum(1)/mx.maximum(qmask.sum(1,keepdims=True),1)
        end=(x*(ids==ASSISTANT)[:,:,None]).sum(1)
        return scores,self.write(mx.concatenate([pooled,end],-1))

class Unified(Decoder):
    def attach(self,folder):
        info=json.loads((folder/'ground.json').read_text())
        path=folder/'ground.safetensors'
        if digest(path)!=info['sha256'] or info['decoder']!=self.checksum:
            raise ValueError('Grounding weights do not match the decoder')
        self.ground=Grounding()
        self.ground.load_weights(str(path))
        self.ground.eval()
        self.tok=Tokenizer()

    def inspect(self,text,passage=''):
        tokens=self.tok.encode(passage)
        seq=[BOS,*tokens,USER,*self.tok.encode(text),ASSISTANT]
        if len(seq)>CONTEXT: return None,0.,0.
        ids=mx.array([seq])
        h,_=hidden(self,ids)
        span,write=self.ground(h,ids)
        prob=mx.softmax(span[0],axis=-1)
        start,end=prob.argmax(-1).tolist()
        confidence=prob.max(-1).min().item()
        value=None
        if 1<=start<=end<=len(tokens) and end-start<32:
            value=self.tok.decode(seq[start:end+1]).strip()
            if not value or value not in passage: value=None
        return value,confidence,mx.softmax(write[0],axis=-1)[1].item()

def decoder(folder=ROOT/'foundation',attach=True,fast=True):
    meta=json.loads((folder/'meta.json').read_text())
    path=folder/'model.safetensors'
    if digest(path)!=meta['sha256']: raise ValueError('Decoder checksum mismatch')
    for name in ('model.py','tokenizer.py','vocab.json','config.json'):
        if digest(ROOT/name)!=meta['spec']['hashes'][name]:
            raise ValueError('Incompatible checkpoint: '+name)
    net=Unified('fp16' if fast else 'fp32')
    net.load_weights(str(path))
    net.checksum=meta['sha256']
    if fast:
        for layer in net.layers:
            for proj in (layer.qkv,layer.out,layer.gate,layer.down):
                proj.weight=proj.weight.astype(net.dtype)
    if attach: net.attach(folder)
    net.eval()
    mx.eval(net.parameters())
    return net
