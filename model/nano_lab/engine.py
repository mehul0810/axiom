"""Compute the full-vocabulary supervised loss only at labeled positions."""
import math

import numpy as np

from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER
from model.nano11.train import EXPORT

PARENT_SHA = "7d4753bc4fc4f6843e8011abe90adf059107ab508f8494137016014e324f4925"


def labels(batch):
    """Each input from ASSISTANT through the last answer token predicts one label."""
    prompts = np.cumsum((batch == USER).astype(np.int8) - (batch == ASSISTANT), axis=1)
    if np.any((prompts < 0) | (prompts > 1)) or np.any(prompts[:, -1]):
        raise ValueError("Unbalanced prompt")
    spans = np.cumsum((batch == ASSISTANT).astype(np.int8) - (batch == EOS), axis=1)
    if np.any((spans < 0) | (spans > 1)) or np.any(spans[:, -1]):
        raise ValueError("Unbalanced assistant span")
    mask = spans[:, :-1]
    if not np.any(mask) or np.any((batch == BOS) & ((spans + prompts) > 0)) or np.any(spans + prompts > 1):
        raise ValueError("Missing or padded answer")
    return mask.astype(np.float32)


def selection(mask):
    """Round up to a reusable graph size, giving filler positions zero weight."""
    if not np.any(mask) or np.any((mask != 0) & (mask != 1)):
        raise ValueError("Selective projection requires a nonempty binary answer mask")
    idx = np.flatnonzero(mask).astype(np.uint32)
    n = len(idx)
    size = 128*((n+127)//128)
    return np.pad(idx,(0,size-n)), (np.arange(size)<n).astype(np.float32)


def projected_loss(net, batch, positions, valid):
    import mlx.core as mx
    import mlx.nn as nn
    hidden, _ = net.hidden(batch[:, :-1])
    hidden = hidden.reshape(-1,hidden.shape[-1])[positions]
    logits = hidden @ net.embed.weight.astype(hidden.dtype).T
    tokens = batch[:, 1:].reshape(-1)[positions]
    ce = nn.losses.cross_entropy(logits.astype(mx.float32), tokens)
    return (ce*valid).sum()/valid.sum()


def initialize(net):
    from model.nano.__main__ import verify
    if verify(EXPORT)["sha256"] != PARENT_SHA:
        raise ValueError("Unexpected Nano 1.1 parent")
    net.load_weights(str(EXPORT/"model.safetensors"),strict=True)


class Projected:
    """Same optimizer, loss scaling and clipping as the pinned Nano engine."""
    def __init__(self):
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_map
        from model.nano.engine import Engine
        base = Engine()
        self.net, self.opt = net, opt = base.net, base.opt
        state = [net.state,opt.state]
        grad = nn.value_and_grad(net,lambda model,b,i,v: projected_loss(model,b,i,v)*32.)

        def update(batch, positions, valid, lr):
            opt.learning_rate = lr
            value, gradients = grad(net,batch,positions,valid)
            gradients, norm = optim.clip_grad_norm(
                tree_map(lambda x:x/32.,gradients),1.)
            opt.update(net,gradients)
            return value/32.,norm
        self.update = mx.compile(update, inputs=state, outputs=state)

    def step(self,batch,mask,lr):
        import mlx.core as mx
        idx, valid = selection(mask)
        value,norm = self.update(mx.array(batch),mx.array(idx),mx.array(valid),mx.array(lr,mx.float32))
        mx.eval(value,norm,self.net.parameters(),self.opt.state)
        if not math.isfinite(value.item()+norm.item()):
            raise ArithmeticError("Nonfinite update, last complete checkpoint preserved")
        return value.item()
