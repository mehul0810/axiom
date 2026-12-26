"""Matched adaptation with frozen Axiom logits only on rehearsal tokens."""
import math

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np

from model.nano.model import Decoder
from model.nano_lab.engine import selection


class LowRank(nn.Module):
    """Block consumes a weight directly, so expose the sum and fold it on export."""
    def __init__(self, weight, rank=16):
        super().__init__()
        self.base = weight
        self.freeze(keys=["base"])
        self.a = mx.random.normal((rank,weight.shape[1])) / math.sqrt(weight.shape[1])
        self.b = mx.zeros((weight.shape[0],rank))

    @property
    def weight(self):
        return self.base + self.b @ self.a


def adapt(net):
    net.freeze()
    for block in net.layers[-6:]:
        for key in ("out","down"):
            block[key] = LowRank(block[key].weight)


def fold(net):
    for block in net.layers[-6:]:
        for key in ("out","down"):
            matrix = block[key].weight
            block[key] = nn.Linear(matrix.shape[1],matrix.shape[0],bias=False)
            block[key].weight = matrix


def project(net,x,positions):
    states,_ = net.hidden(x[:,:-1])
    selected = states.reshape(-1,states.shape[-1])[positions]
    return (selected @ net.embed.weight.astype(states.dtype).T).astype(mx.float32)


def objective(logits,teacher,target,valid,replay):
    ce = nn.losses.cross_entropy(logits,target)
    log_p = nn.log_softmax(mx.stop_gradient(teacher),axis=-1)
    kl = (mx.exp(log_p)*(log_p-nn.log_softmax(logits,axis=-1))).sum(axis=-1)
    losses = mx.where(replay,0.25*ce+4.0*kl,ce)
    return (losses*valid).sum()/valid.sum()


class Trainer:
    def __init__(self,path,arm,seed):
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        mx.random.seed(seed)
        self.teacher = Decoder("fp16")
        self.teacher.load_weights(str(path),strict=True)
        self.teacher.freeze()
        self.teacher.eval()
        self.net = Decoder("fp16")
        self.net.load_weights(str(path),strict=True)
        if arm=="adapter":
            adapt(self.net)
        elif arm!="full":
            raise ValueError("Unknown training arm")
        self.count = sum(w.size for _,w in tree_flatten(self.net.trainable_parameters()))
        self.opt = optim.AdamW(0.0001,betas=[0.9,0.95],weight_decay=0.01)
        self.opt.init(self.net.trainable_parameters())
        mx.eval(self.net.parameters(),self.teacher.parameters(),self.opt.state)
        state = [self.net.state,self.opt.state]

        def loss(x,i,v,replay):
            logits = project(self.net,x,i)
            reference = project(self.teacher,x,i)
            target = x[:,1:].reshape(-1)[i]
            return 32.*objective(logits,reference,target,v,replay)

        grad_fn = nn.value_and_grad(self.net,loss)

        def update(x,i,v,replay,lr):
            self.opt.learning_rate = lr
            loss,grad = grad_fn(x,i,v,replay)
            grad,norm = optim.clip_grad_norm(tree_map(lambda z:z/32.,grad),1.)
            self.opt.update(self.net,grad)
            return loss/32.,norm

        self.update = mx.compile(update,inputs=state,outputs=state)

    def step(self,x,mask,rehearsal,lr):
        idx,valid = selection(mask)
        replay = np.asarray(rehearsal,dtype=bool)[idx//mask.shape[1]]
        loss,norm = self.update(mx.array(x),mx.array(idx),mx.array(valid),mx.array(replay),
                                mx.array(lr,mx.float32))
        mx.eval(loss,norm,self.net.parameters(),self.opt.state)
        if not math.isfinite(loss.item()+norm.item()):
            raise ValueError("Nonfinite optimizer step")
        return loss.item()
