"""Causal generation with bounded context, explicit separators and a per-call KV cache."""
from paths17 import *
from tokenizer import BOS,EOS,USER,ASSISTANT,Tokenizer
from model import CONTEXT
import mlx.core as mx
import numpy as np
import re,unicodedata

def clean(text):
    return ''.join(ch if ch=='\n' or not unicodedata.category(ch).startswith('C') else ' ' for ch in text.expandtabs(4)).strip()

def failed(answer,prompt):
    words=re.findall(r"\w+",answer.casefold())
    grams=[tuple(words[i:i+3]) for i in range(len(words)-2)]
    return (not words or '\ufffd' in answer or (grams and len(set(grams))<.7*len(grams))
            or bool(re.search(r'([^\s])\1{6,}',answer)) or answer.casefold()==prompt.casefold())

class Generate:
    def __init__(self,net,tokens=64,temp=.5,seed=171):
        self.net=net
        self.tok=Tokenizer()
        self.controls=[t for t in self.tok.control if self.tok.decode([t]) not in ('\n','\t')]
        self.formatting=set(self.tok.encode('\n\t '))
        self.limit=tokens
        self.temp=temp
        self.rng=np.random.default_rng(seed)

    def prompt(self,text,history=(),memory=(),complete=False):
        if not text.strip() or len(text)>8192: raise ValueError('Use a non-empty prompt under 8193 characters.')
        ids=self.tok.encode(text)
        request=ids if complete else [USER,*ids,ASSISTANT]
        remaining=CONTEXT-1-len(request)-self.limit
        if remaining<0: raise ValueError('Shorten the prompt to leave room in the 2048-token context.')
        earlier=[]
        facts=[]
        if not complete:
            for fact in memory:
                encoded=self.tok.encode(fact+'\n')
                if len(encoded)>remaining: continue
                facts+=encoded
                remaining-=len(encoded)
            for q,a in reversed(history):
                pair=[USER,*self.tok.encode(q),ASSISTANT,*self.tok.encode(' '+a)]
                if len(pair)>remaining: break
                earlier=pair+earlier
                remaining-=len(pair)
        return [BOS,*facts,*earlier,*request]

    def __call__(self,text,history=(),memory=(),complete=False):
        ids=self.prompt(text,history,memory,complete)
        cache=None
        tokens=[]
        for _ in range(self.limit):
            z,cache=self.net(mx.array([ids]),cache,only_last=True)
            scores=np.array(z[0,0],dtype='f')
            # Preserve structural whitespace needed for source code and lists.
            scores[self.controls]=-np.inf
            if tokens:
                recent=[t for t in tokens[-32:] if t not in self.formatting]
                scores[np.unique(recent).astype(int)]-=.32
            if self.temp==0:
                t=int(scores.argmax())
            else:
                top=np.argpartition(scores,-32)[-32:]
                w=np.exp((scores[top]-scores[top].max())/self.temp)
                t=int(self.rng.choice(top,p=w/w.sum()))
            if t in (BOS,EOS,USER,ASSISTANT): break
            tokens.append(t)
            ids=[t]
        return clean(self.tok.decode(tokens))
