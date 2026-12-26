"""Joint next-token and extractive supervision on one causal Nano backbone."""
import math

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

from model.nano.model import Decoder, WIDTH
from model.nano_lab.engine import selection


class Boundaries(nn.Module):
    """Two attention distributions. The assistant marker means no copy."""
    dim = 128

    def __init__(self):
        super().__init__()
        self.query = nn.Linear(WIDTH,2*self.dim,bias=False)
        self.key = nn.Linear(WIDTH,2*self.dim,bias=False)

    def __call__(self,hidden,last):
        batch,length,_ = hidden.shape
        question = hidden[mx.arange(batch),last].astype(mx.float32)
        q = self.query(question).reshape(batch,2,1,self.dim)
        k = self.key(hidden.astype(mx.float32)).reshape(batch,length,2,self.dim)
        score = (q @ k.transpose(0,2,3,1)).squeeze(2) * self.dim**-0.5
        positions = mx.arange(length)[None,None,:]
        return mx.where((positions>=2)&(positions<=last[:,None,None]),score,-1e5)


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.language = Decoder("fp16")
        self.reader = Boundaries()

    def __call__(self,tokens,indices,valid,labels):
        states,_ = self.language.hidden(tokens[:,:-1])
        selected = states.reshape(-1,WIDTH)[indices]
        logits = selected @ self.language.embed.weight.astype(selected.dtype).T
        target = tokens[:,1:].reshape(-1)[indices]
        token_loss = nn.losses.cross_entropy(logits.astype(mx.float32),target)
        # Answer tokens after the assistant marker can never be span candidates.
        # States through that marker cannot attend to subsequent answer tokens.
        scores = self.reader(states,labels[:,0])
        span_loss = nn.losses.cross_entropy(scores,labels[:,1:]).mean()
        return (token_loss*valid).sum()/valid.sum()+0.5*span_loss


class Trainer:
    def __init__(self,path,seed):
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        mx.random.seed(seed)
        net = self.net = Joint()
        net.language.load_weights(str(path),strict=True)
        opt = self.opt = optim.AdamW(0.0001,betas=[0.9,0.95],weight_decay=0.05)
        opt.init(net.trainable_parameters())
        mx.eval(net.parameters(),opt.state)
        state = [net.state,opt.state]
        gradient = nn.value_and_grad(net,lambda model,x,i,v,y:model(x,i,v,y)*32.)

        def update(x,i,v,y,lr):
            opt.learning_rate = lr
            loss,grad = gradient(net,x,i,v,y)
            grad,norm = optim.clip_grad_norm(tree_map(lambda z:z/32.,grad),1.)
            opt.update(net,grad)
            return loss/32.,norm

        self.update = mx.compile(update,inputs=state,outputs=state)

    def step(self,tokens,mask,labels,rate):
        indices,valid = selection(mask)
        loss,norm = self.update(mx.array(tokens),mx.array(indices),mx.array(valid),
                                mx.array(labels),mx.array(rate,mx.float32))
        mx.eval(loss,norm,self.net.parameters(),self.opt.state)
        if not math.isfinite(loss.item()+norm.item()):
            raise ArithmeticError("Nonfinite update")
        return loss.item()
