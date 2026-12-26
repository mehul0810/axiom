"""Independently initialized readers predict a source word or an ordered program."""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from model.nano12 import spans
from model.nano14 import digits
from . import features as ft

DIM = 96
NOPS = len(ft.OPS)
# Both readers must agree before a new action can replace language generation.
MODE_MIN = .98
WORD_MIN = .80
STEP_MIN = .72


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(spans.BUCKETS,48)
        self.project = nn.Linear(48+spans.FEATURES+ft.EXTRA,DIM)
        self.convs = [nn.Conv1d(DIM,DIM,5,padding=2) for _ in range(4)]
        self.norms = [nn.LayerNorm(DIM) for _ in self.convs]
        self.exchange = [nn.Linear(DIM,DIM,bias=False) for _ in range(2)]
        self.attention = [nn.MultiHeadAttention(DIM,4) for _ in range(3)]
        self.pre = [nn.LayerNorm(DIM) for _ in self.attention]
        self.final = nn.LayerNorm(DIM)
        self.action = nn.Linear(2*DIM,len(ft.ACTIONS))
        self.select = nn.Linear(DIM,1)
        self.operand = nn.Linear(DIM,4)
        self.step = nn.Linear(2*DIM,3*NOPS)

    def __call__(self,words,flags,links,mask):
        valid = mask[...,None]
        x = self.project(mx.concatenate([self.words(words),flags],axis=-1))
        for i,(layer,norm) in enumerate(zip(self.convs,self.norms)):
            h = norm(x)*valid
            x = x+nn.gelu(layer(h))
            if i in (1,3):
                # Exchange context across consecutive mentions of a word.
                linked = h[mx.arange(words.shape[0])[:,None],links]
                x = x+self.exchange[i//2](linked-h)
            if i:
                z = self.pre[i-1](x)
                x = x+self.attention[i-1](z,z,z,mask=mask[:,None,None,:])
        x = self.final(x)
        mean = (x*valid).sum(axis=1)/valid.sum(axis=1)
        peak = mx.where(valid,x,-1e4).max(axis=1)
        pooled = mx.concatenate([mean,peak],axis=-1)
        pick = mx.where(mask,self.select(x)[:,:,0],-1e4)
        positions = mx.where(flags[:,:,1:2]>0,self.operand(x),-1e4).transpose(0,2,1)
        return self.action(pooled),pick,positions,self.step(pooled).reshape(-1,3,NOPS)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.readers = [Reader(),Reader()]
        self.cells = nn.Embedding(digits.STATES,30)
        self.cells.weight = mx.zeros_like(self.cells.weight)

    def transitions(self):
        logits = self.cells.weight
        digit = mx.where(logits.max(axis=1)>0,logits[:,:10].argmax(axis=1).astype(mx.int32),-1)
        carry = logits[:,10:].argmax(axis=1).astype(mx.int32)
        return mx.stack([digit,carry],axis=1).tolist()


def interpret(data,probabilities):
    pieces,_,_,_,numbers = data
    route,word,positions,steps = probabilities
    if route[ft.WORD]>=MODE_MIN and not numbers:
        i = max(range(len(pieces)),key=word.__getitem__)
        if word[i]>=WORD_MIN and pieces[i][0].isalpha():
            return ft.WORD,i
    if route[ft.NUMBER]>=MODE_MIN and len(numbers) in (3,4):
        order = tuple(max(numbers,key=p.__getitem__) for p in positions[:len(numbers)])
        if set(order)!=set(numbers) or not all(positions[j][i]>=STEP_MIN for j,i in enumerate(order)):
            return None
        choices = tuple(max(range(NOPS),key=p.__getitem__) for p in steps[:len(numbers)-1])
        if all(steps[j][i]>=STEP_MIN for j,i in enumerate(choices)):
            return ft.NUMBER,order,choices
    return None


def answer(data,plan,table):
    pieces = data[0]
    if plan[0]==ft.WORD:
        return pieces[plan[1]][0]
    _,positions,ops = plan
    raw = [pieces[i][0] for i in positions]
    if any(not w.isascii() or not w.isdecimal() or len(w)>3 for w in raw):
        return None
    result = raw[0]
    for op_id,y in zip(ops,raw[1:],strict=True):
        op = ft.OPS[op_id]
        values = [int(y),int(result)] if op.startswith("r") else [int(result),int(y)]
        result = digits.predict(table,values,[op.lstrip("r")])
        if result is None:
            return None
    return result


def agree(head,data):
    args = tuple(map(mx.array,ft.inputs([data])))
    scores = [[mx.softmax(x[0],axis=-1) for x in reader(*args)] for reader in head.readers]
    mx.eval(scores)
    left,right = [interpret(data,[p.tolist() for p in outputs]) for outputs in scores]
    return left if left==right else None


class Decoder(nn.Module):
    def __init__(self,parent,head=None):
        super().__init__()
        self.parent = parent
        self.head = Head() if head is None else head
        self._table = None

    @property
    def language(self):
        return self.parent.language

    def count(self):
        return sum(p.size for _,p in tree_flatten(self.parameters()))

    def span(self,text):
        original = self.parent.span(text)
        if original is not None:
            return original
        data = ft.encode(text)
        if data is None or len(data[-1]) not in (0,3,4):
            return None
        plan = agree(self.head,data)
        if plan is None:
            return None
        if self._table is None:
            self._table = self.head.transitions()
        return answer(data,plan,self._table)
