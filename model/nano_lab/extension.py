"""A shared trainable final decoder layer with an optional auxiliary task."""
import math
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np

from model.nano.model import Block, WIDTH
from model.nano_lab.engine import selection


def gate(original,updated,margin):
    """Keep confident corrections and retain the learned distribution on agreements."""
    a,b = (mx.softmax(logits.astype(mx.float32),axis=-1) for logits in (original,updated))
    return (a.argmax(-1)==b.argmax(-1)) | (b.max(-1)-a.max(-1)>margin)


class Extended:
    """One frozen trunk and one residual block. No task labels or external decoder."""
    def __init__(self,base,layer,margin):
        self.base,self.layer,self.margin = base,layer,margin
        self.embed,self.dtype = base.embed,base.dtype

    def hidden(self,ids,cache=None,only_last=False):
        # The extension needs every prefill position, including across Recall boundaries.
        h,states = self.base.hidden(ids,None if cache is None else cache[:-1])
        u,kv = self.layer(h,None if cache is None else cache[-1])
        if only_last:
            h,u = h[:,-1:],u[:,-1:]
        weight = self.embed.weight.astype(self.dtype).T
        use = gate(h@weight,u@weight,self.margin)
        return mx.where(use[...,None],u,h),states+[kv]

    def __call__(self,ids,cache=None,only_last=False):
        y,state = self.hidden(ids,cache,only_last)
        return y@self.embed.weight.astype(self.dtype).T,state


class Update(nn.Module):
    def __init__(self,auxiliary=False):
        super().__init__()
        self.layer = Block()
        if auxiliary:
            self.labels = nn.Linear(WIDTH,12,bias=False)

    def objective(self,h,weight,target,idx,valid,first,labels):
        states,_ = self.layer(h,None)
        selected = states.reshape(-1,WIDTH)[idx]
        logits = (selected@weight.T).astype(mx.float32)
        ce = nn.losses.cross_entropy(logits,target)
        loss = (valid*ce).sum()/valid.sum()
        if "labels" in self:
            # The assistant role sees the prompt but no answer or intermediate value.
            queries = states[mx.arange(h.shape[0]),first].astype(mx.float32)
            scores = self.labels(queries).reshape(-1,4)
            classes = labels.reshape(-1)
            terms = nn.losses.cross_entropy(scores,mx.maximum(classes,0))
            mask = (classes>=0).astype(mx.float32)
            loss = loss+.25*(mask*terms).sum()/mx.maximum(mask.sum(),1.)
        return loss*32.


class Fit:
    def __init__(self,base,start=None,auxiliary=False):
        self.base = base
        self.net = net = Update(auxiliary)
        if start is not None:
            net.layer.load_weights(start,strict=True)
        self.opt = opt = optim.AdamW(.0001,betas=[.9,.95],weight_decay=.01)
        opt.init(net.trainable_parameters())
        mx.eval(net.parameters(),opt.state)
        grad = nn.value_and_grad(net,net.objective)
        state = [net.state,opt.state]

        def update(h,weight,target,idx,valid,first,labels,rate):
            opt.learning_rate = rate
            loss,gradient = grad(h,weight,target,idx,valid,first,labels)
            clipped,norm = optim.clip_grad_norm(tree_map(lambda x:x/32.,gradient),1.)
            opt.update(net,clipped)
            return loss/32.,norm
        self.update = mx.compile(update,inputs=state,outputs=state)

    def step(self,x,mask,labels,rate):
        idx,valid = selection(mask)
        target = x[:,1:].reshape(-1)[idx]
        first = mask.argmax(axis=1).astype(np.int32)
        h,_ = self.base.hidden(mx.array(x[:,:-1]))
        args = map(mx.array,(target,idx,valid,first,np.array(labels,np.int32)))
        value,norm = self.update(h,self.base.embed.weight,*args,mx.array(rate,mx.float32))
        mx.eval(value,norm,self.net.parameters(),self.opt.state)
        if not math.isfinite(value.item()+norm.item()):
            raise ArithmeticError("Invalid residual update")
        return value.item()
