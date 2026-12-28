"""Rank-16 attention adaptation with reference-gradient protection."""
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from model.nano38.network import Language


class Update(nn.Module):
    def __init__(self,weight):
        super().__init__()
        object.__setattr__(self,"original",weight)
        self.left = mx.zeros((weight.shape[0],16))
        self.right = mx.random.normal((16,weight.shape[1]))*.03

    @property
    def weight(self):
        return self.original+self.left@self.right


def attach(net):
    model = Language("full",net.base)
    model.freeze()
    mx.random.seed(4201)
    for layer in model.core.layers:
        for key in ("qkv","out"):
            setattr(layer,key,Update(getattr(layer,key).weight))
    params = tree_flatten(model.trainable_parameters())
    if len(params)!=48 or any(k.split(".")[-1] not in ("left","right") for k,_ in params):
        raise ValueError("Unexpected trainable weights")
    return model


def dot(a,b):
    return sum((v*w).sum() for (_,v),(_,w) in zip(tree_flatten(a),tree_flatten(b),strict=True))


def protect(task,prior):
    cross = dot(task,prior)
    norm = dot(prior,prior)
    scale = mx.minimum(cross,0.)/mx.maximum(norm,1e-18)
    return tree_map(lambda a,b:a-scale*b+.2*b,task,prior),cross


def trainer(model):
    opt = optim.AdamW(.001,weight_decay=.001)
    opt.init(model.trainable_parameters())

    def loss(x,mask,teacher,split):
        prob = mx.clip(model.probabilities(x[:,:-1],x[:,1:]),1e-7,1-1e-7)
        # Preserve the frozen teacher's target vs all other tokens on rehearsal turns.
        values = mx.where(split, -mx.log(prob),
                          -teacher*mx.log(prob)-(1-teacher)*mx.log(1-prob))
        return (values*mask).sum()/mask.sum()

    grad = nn.value_and_grad(model,loss)
    state = [model.state,opt.state]

    def step(x,mask,replay,keep,teacher,lr):
        value,a = grad(x,mask,mx.zeros(mask.shape),mx.array(True))
        _,b = grad(replay,keep,teacher,mx.array(False))
        g,cross = protect(a,b)
        clipped,norm = optim.clip_grad_norm(g,1.)
        opt.learning_rate = lr
        opt.update(model,clipped)
        return value,cross,norm
    return mx.compile(step,inputs=state,outputs=state),opt
