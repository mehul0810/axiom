"""Mixed precision AdamW with float32 master parameters and gradient clipping."""
import math

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

from .model import Decoder


def rate(step, total):
    warm = min(100, max(1, total//10))
    progress = max(0, (step-warm)/max(1, total-warm))
    return .0005 * min(1., (step+1)/warm) * (.12+.88*(1+math.cos(math.pi*progress))/2)


def loss(net, tokens, weights):
    logits, _ = net(tokens[:, :-1])
    ce = nn.losses.cross_entropy(logits.astype(mx.float32), tokens[:, 1:])
    return (ce * weights).sum() / weights.sum()


class Engine:
    def __init__(self):
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        mx.random.seed(1001)
        net = self.net = Decoder("fp16")
        opt = self.opt = optim.AdamW(.0001, betas=[.9, .95], weight_decay=.08)
        opt.init(net.trainable_parameters())
        mx.eval(net.parameters(), opt.state)
        state = [net.state, opt.state]
        grad = nn.value_and_grad(net, lambda m, b, w: loss(m, b, w)*32.)

        def update(batch, weights, lr):
            opt.learning_rate = lr
            value, g = grad(net, batch, weights)
            g, norm = optim.clip_grad_norm(tree_map(lambda a: a/32., g), 1.)
            opt.update(net, g)
            return value/32., norm

        self.update = mx.compile(update, inputs=state, outputs=state)

    def step(self, batch, weights, lr):
        value, norm = self.update(mx.array(batch), mx.array(weights), mx.array(lr, mx.float32))
        mx.eval(value, norm, self.net.parameters(), self.opt.state)
        if not math.isfinite(value.item()+norm.item()):
            raise ArithmeticError("Nonfinite update, last complete checkpoint preserved")
        return value.item()
