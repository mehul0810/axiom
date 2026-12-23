from functools import partial
import math,time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from model import Decoder,loss

def limits():
    mx.set_memory_limit(7*1024**3)
    mx.set_cache_limit(512*1024**2)

def rate(step,total):
    warm=min(80,max(1,total//10))
    progress=max(0,(step-warm)/max(1,total-warm))
    return .00055*min(1.,(step+1)/warm)*(.12+.88*(1+math.cos(math.pi*progress))/2)

class Engine:
    def __init__(self,precision='fp16',compile=True,seed=111):
        mx.random.seed(seed)
        net=self.net=Decoder(precision)
        opt=self.opt=optim.AdamW(.0001,betas=[.9,.95],weight_decay=.08)
        opt.init(net.trainable_parameters())
        mx.eval(net.parameters(),opt.state)
        self.state=[net.state,opt.state]
        scale=32. if precision=='fp16' else 1.
        grad=nn.value_and_grad(net,lambda m,b:loss(m,b)*scale)
        def update(batch,lr):
            opt.learning_rate=lr
            value,g=grad(net,batch)
            if scale!=1.:
                from mlx.utils import tree_map
                g=tree_map(lambda a:a/scale,g)
            g,norm=optim.clip_grad_norm(g,1.)
            opt.update(net,g)
            return value/scale,norm
        self.update=mx.compile(update,inputs=self.state,outputs=self.state) if compile else update

    def step(self,batch,lr):
        value,norm=self.update(mx.array(batch),mx.array(lr,mx.float32))
        mx.eval(value,norm,self.net.parameters(),self.opt.state)
        if not math.isfinite(value.item()+norm.item()): raise ArithmeticError('nonfinite update, last complete checkpoint preserved')
        return value.item()
