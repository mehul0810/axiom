"""Train two small readers and a shared decimal transducer above frozen Nano 1.3."""
from collections import Counter
from importlib.metadata import version
import json
import math
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from axiom_resources import Planner,model_session
from model.nano11.sources import digest
from . import batches,development,features as ft,prepare,protection,runtime

EPOCHS = 2
TOTAL = EPOCHS*batches.STEPS
CHECKS = tuple(math.ceil(TOTAL*i/4) for i in range(1,5))
STATES = prepare.RUN/"states"


def signature():
    return dict(parent=runtime.PARENT,files=runtime.files(),trainer=digest(Path(__file__)),
                batch=batches.BATCH,total=TOTAL,mlx=version("mlx"),encoding=batches.signature(),
                curriculum=digest(prepare.HERE/"curriculum.json"),
                cache=(prepare.HERE/"batches.sha256").read_text().strip())


def loss(net,words,flags,links,mask,y,cells):
    import mlx.nn as nn
    ce = nn.losses.cross_entropy
    numeric = y[:,0]==ft.NUMBER
    third = y[:,9]
    total = 0.
    for j,reader in enumerate(net.readers):
        action,word,operand,ops = reader(words[j],flags,links,mask)
        route = ce(action,y[:,11])*y[:,10]
        select = ce(word,y[:,1])
        pos = ce(operand,y[:,2:6])
        op = ce(ops,y[:,6:9])
        program = pos[:,:3].sum(axis=1)+op[:,:2].sum(axis=1)+(pos[:,3]+op[:,2])*third
        total = total+route+select*(y[:,0]==ft.WORD)+program*numeric
    logits = net.cells(cells[:,:,0])
    step = ce(logits[:,:,:10],cells[:,:,1])+ce(logits[:,:,10:],cells[:,:,2])
    return (total/len(net.readers)+(step*cells[:,:,3]).sum(axis=1)/3.).mean()


class Engine:
    def __init__(self):
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from .head import Head
        mx.random.seed(prepare.SEED)
        net = self.net = Head()
        opt = self.opt = optim.AdamW(.001,weight_decay=.01)
        opt.init(net.trainable_parameters())
        mx.eval(net.parameters(),opt.state)
        grad = nn.value_and_grad(net,loss)
        state = [net.state,opt.state]

        def update(lr,*data):
            opt.learning_rate = lr
            value,g = grad(net,*data)
            g,norm = optim.clip_grad_norm(g,1.)
            opt.update(net,g)
            return value,norm

        self.update = mx.compile(update,inputs=state,outputs=state)

    def step(self,data,i):
        import mlx.core as mx
        words,flags,*rest = data
        rng = np.random.default_rng(prepare.SEED+i)
        views = []
        for rate in (.06,.18):
            drop = rng.random(words.shape)<rate
            views.append(np.where(drop & (flags[:,:,0]>0),0,words))
        lr = .001*min((i+1)/100,1.)*(.60+.40*math.cos(math.pi*i/TOTAL))
        arrays = map(mx.array,(np.stack(views),flags,*rest))
        value,norm = self.update(mx.array(lr,mx.float32),*arrays)
        mx.eval(value,norm,self.net.parameters(),self.opt.state)
        if not math.isfinite(value.item()+norm.item()):
            raise ArithmeticError("Nonfinite optimizer update")
        return value.item()


def stream(first):
    for epoch in range(first//batches.STEPS,EPOCHS):
        yield from batches.stream(epoch,max(0,first-epoch*batches.STEPS))


def validate(net):
    net.eval()
    net._table = None
    scores = Counter()
    for kind,q,a in development.cases():
        answer = net.span(q)
        scores[kind] += int(answer==a)
        scores["acted"] += int(answer is not None)
        scores["wrong"] += int(answer is not None and answer!=a)
    net._table = None
    net.head.train()
    return dict(scores)


def publish(net,engine,meta):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from model.nano import checkpoint
    with tempfile.TemporaryDirectory(dir=runtime.EXPORT.parent) as tmp:
        folder = Path(tmp)/"export"
        export = dict(meta,head_params=meta["params"],params=net.count())
        checkpoint.publish(folder,SimpleNamespace(net=net,opt=engine.opt),export)
        final = runtime.verify(folder)
        saved = runtime.load(folder,final)
        valid = [mx.isfinite(t).all() for _,t in tree_flatten(saved.head.parameters())]
        if not mx.stack(valid).all().item():
            raise ArithmeticError("Nonfinite exported reader or decimal parameter")
        tensors = runtime.verify_parent(saved)
        if tensors!=runtime.PARENT_TENSORS or runtime.EXPORT.exists():
            raise ValueError("Wrong parent tensor count or export already present")
        folder.rename(runtime.EXPORT)
    print("Parent tensors",tensors,"weight digest",final["sha256"],flush=True)


def train():
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from model.nano import checkpoint
    from .head import Decoder
    if runtime.EXPORT.exists():
        raise FileExistsError(runtime.EXPORT)
    next(prepare.load())
    protection.load()
    expected = (prepare.HERE/"batches.sha256").read_text().strip()
    if digest(batches.CACHE/"index.json")!=expected:
        raise ValueError("Unexpected feature cache")
    planner = Planner("eco")
    with model_session("training",planner=planner):
        mx.set_memory_limit(5*1024**3)
        mx.set_cache_limit(512*1024**2)
        parent = runtime.parent()
        engine = Engine()
        net = Decoder(parent,engine.net)
        spec = signature()
        STATES.mkdir(parents=True,exist_ok=True)
        meta = dict(spec=spec,params=sum(p.size for _,p in tree_flatten(engine.net.parameters())),
                    elapsed=0.,pauses=0,validation=[])
        if any(STATES.glob("step-*.json")):
            meta = checkpoint.restore(STATES,engine,spec)
        first = int(engine.opt.step.item())
        done = [n for n in CHECKS if n<=first]
        if first not in (0,*CHECKS) or [v["step"] for v in meta["validation"]]!=done:
            raise ValueError("Unexpected saved progress")
        tick = time.monotonic()
        losses = []
        for i,data in enumerate(stream(first),first):
            if i>=TOTAL:
                raise ValueError("Unexpected extra batch")
            if i%50==0:
                planner.before_load()
            losses.append(engine.step(data,i))
            if i%100==0:
                print("step",i+1,"of",TOTAL,"loss",round(losses[-1],4),flush=True)
            if i+1 in CHECKS:
                meta["elapsed"] += time.monotonic()-tick
                if engine.opt.step.item()!=i+1:
                    raise ValueError("Optimizer position drift")
                rec = dict(step=i+1,loss=sum(losses)/len(losses),dev=validate(net))
                meta["validation"].append(rec)
                print(json.dumps(rec),flush=True)
                checkpoint.save(STATES,engine,meta)
                losses.clear()
                tick = time.monotonic()
        if engine.opt.step.item()!=TOTAL:
            raise ValueError("Incomplete training")
        publish(net,engine,meta)


if __name__=="__main__":
    train()
