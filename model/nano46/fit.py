"""Matched teacher-forced candidate scoring with a single loss coefficient changed."""
import time
import math
from pathlib import Path
import numpy as np
from model.nano45.fit import Pilot,learning,train,worker,read,digest
from .data import examples,p

ROOT = p.BASE/"experiment46"
HERE = Path(__file__).parent
PIN = HERE/"seal.json"
ARMS = {"plain":0.,"contrast":.5}


def encode(pairs):
    triples = [(q,v) for i,(q,a) in enumerate(pairs) for v in (a,pairs[i^1][1])]
    rows = list(p.encoding.encode_pairs(p.Tokenizer(),triples))
    if len(set(map(tuple,rows[::2])))!=len(pairs):
        raise ValueError("Duplicate records")
    widths = [max(len(a),len(b)) for a,b in zip(rows[::2],rows[1::2],strict=True)]
    order = learning.schedule([range(w) for w in widths])
    return rows,order


def identity(pairs,order):
    return dict(parent=Pilot().verify(),records=train.public.digest(pairs),order=train.public.digest(order),
                files=p.files([HERE/"fit.py",HERE/"data.py",p.ROOT/"evals/nano46.py",
                              p.ROOT/"model/nano42/network.py",Path(learning.__file__)]))


def stepper(model):
    from model.nano42.network import mx,nn,optim
    opt = optim.AdamW(.001,weight_decay=.001)
    opt.init(model.trainable_parameters())

    def objective(ids,mask,beta):
        prob = model.probabilities(ids[:,:-1],ids[:,1:])
        nll = -(mx.log(mx.maximum(prob,1e-9))*mask).sum(axis=1)
        correct,wrong = nll[::2],nll[1::2]
        ce = correct.sum()/mask[::2].sum()
        margin = mx.logaddexp(mx.zeros_like(correct),correct-wrong).mean()
        return ce+beta*margin

    grad = nn.value_and_grad(model,objective)
    state = [model.state,opt.state]
    def step(ids,mask,beta,lr):
        value,g = grad(ids,mask,beta)
        clipped,norm = optim.clip_grad_norm(g,1.)
        opt.learning_rate = lr
        opt.update(model,clipped)
        return value,norm
    return mx.compile(step,inputs=state,outputs=state),opt


def run(label):
    from model.nano42.network import mx,attach
    pairs = examples()
    rows,order = encode(pairs)
    fit = HERE/(label+".json")
    path = ROOT/(label+".safetensors")
    if fit.exists() or path.exists() or identity(pairs,order)!=read(PIN)["identity"]:
        raise ValueError("Already fitted or changed data")
    with worker.model_session("training",planner=worker.Planner("eco")):
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(9*1024**3)
        mx.set_cache_limit(512*1024**2)
        mx.reset_peak_memory()
        model = attach(Pilot().load())
        step,opt = stepper(model)
        losses = []
        total = targets = 0
        start = time.monotonic()
        for i,(width,ix) in enumerate(order,1):
            ids,weights,n,_ = learning.batch(rows,width,[j for k in ix for j in (2*k,2*k+1)])
            mask = (weights>1).astype(np.float32)
            lr = .001*min(1,i/20)*(.55+.45*math.cos(math.pi*i/len(order)))
            value,norm = step(mx.array(ids),mx.array(mask),mx.array(ARMS[label]),mx.array(lr))
            mx.eval(model.parameters(),opt.state,value,norm)
            if not math.isfinite(value.item()+norm.item()):
                raise ValueError(i)
            total += n
            targets += int(mask[::2].sum())
            losses.append(value.item())
            if i%40==0:
                print(label,i,len(order),sum(losses[-40:])/40)
        seconds = time.monotonic()-start
        model.save(path)
        train.save(fit,dict(weights=digest(path),seal=digest(PIN),coefficient=ARMS[label],
                   parameters=model.count(),records=len(pairs),targets=targets,processed=total,
                   steps=len(order),losses=train.public.digest(losses),seconds=seconds,peak=mx.get_peak_memory()))


if __name__=="__main__":
    import sys
    run(sys.argv[1])
