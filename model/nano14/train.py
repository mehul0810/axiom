"""One supervised pass with validation and restartable quarter checkpoints."""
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
from . import batches,development,digits,features,layout,prepare,runtime

TOTAL = math.ceil(batches.size()/batches.BATCH)
CHECKS = [math.ceil(TOTAL*i/4) for i in range(1,5)]
STATES = prepare.RUN/"states"


def signature():
    return dict(parent=runtime.PARENT,files=runtime.files(),trainer=digest(Path(__file__)),
                batch=batches.BATCH,total=TOTAL,mlx=version("mlx"),encoding=batches.signature(),
                curriculum=digest(prepare.HERE/"curriculum.json"),
                cache=(prepare.HERE/"batches.sha256").read_text().strip())


def loss(net,language,tokens,offsets,words,flags,mask,labels,tags,cells):
    import mlx.nn as nn
    ce = nn.losses.cross_entropy
    mode,span,role,width,slots,ops = net(language,tokens,offsets,words,flags,mask)
    action = labels[:,0]
    route = ce(mode,action)*(1.+3.*(action==features.DEFER))
    extract = ce(span,labels[:,1])
    use = tags[:,:,0]!=layout.SKIP
    weights = mask*(.18+.82*use)
    typed = ce(role,tags[:,:,0])+use*ce(width,tags[:,:,1])
    typed = (typed*weights).sum(axis=1)/weights.sum(axis=1)
    n = len(digits.OPERATIONS)
    operation = ce(ops[:,:n],labels[:,5])+ce(ops[:,n:],labels[:,6])
    pointers = ce(slots,labels[:,2:5])
    numeric = operation+pointers[:,0]+pointers[:,1]+pointers[:,2]*(labels[:,6]!=n)
    # Supervise the two outputs of each decimal transition independently.
    logits = net.cells(cells[:,:,0])
    cell = ce(logits[:,:,:10],cells[:,:,1])+ce(logits[:,:,10:],cells[:,:,2])
    numeric = numeric+(cell*cells[:,:,3]).sum(axis=1)/3.
    return (route+extract*(action==features.SPAN)+2.*typed*(action==features.TYPED)
            +numeric*(action==features.NUMBER)).mean()


class Engine:
    def __init__(self,language):
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from .head import Head
        mx.random.seed(prepare.SEED)
        net = self.net = Head()
        opt = self.opt = optim.AdamW(.001,weight_decay=.01)
        opt.init(net.trainable_parameters())
        mx.eval(net.parameters(),opt.state)
        # Only adapter, output heads and decimal transition weights enter AdamW.
        grad = nn.value_and_grad(net,lambda m,*args:loss(m,language,*args))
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
        tokens,offsets,words,flags,*rest = data
        drop = np.random.default_rng(prepare.SEED+i).random(words.shape)<.2
        words = np.where(drop & (flags[:,:,2]>0),0,words)
        lr = .001*min((i+1)/100,1.)*(.70+.30*math.cos(math.pi*i/TOTAL))
        arrays = map(mx.array,(tokens,offsets,words,flags,*rest))
        value,norm = self.update(mx.array(lr,mx.float32),*arrays)
        mx.eval(value,norm,self.net.parameters(),self.opt.state)
        if not math.isfinite(value.item()+norm.item()):
            raise ArithmeticError("Nonfinite optimizer update")
        return value.item()


def validate(net):
    from evals.public_transfer import grade
    data = list(development.cases())
    old = json.loads((prepare.earlier.HERE/"development.json").read_text())
    data.extend(("previous",r["prompt"],r["answer"]) for r in old)
    net.eval()
    net._table = None
    counts = Counter()
    for group,text,key in data:
        reply = net.span(text)
        case = dict(grade="exact" if isinstance(key,str) else "json",expected=key)
        counts[group] += int(reply is not None and grade(case,reply))
    net._table = None
    net.head.train()
    return dict(counts)


def publish(net,engine,meta):
    from model.nano import checkpoint
    with tempfile.TemporaryDirectory(dir=runtime.EXPORT.parent) as tmp:
        folder = Path(tmp)/"export"
        export = dict(meta,head_params=meta["params"],params=net.count())
        checkpoint.publish(folder,SimpleNamespace(net=net,opt=engine.opt),export)
        final = runtime.verify(folder)
        tensors = runtime.verify_parent(runtime.load(folder,final))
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
    expected = (prepare.HERE/"batches.sha256").read_text().strip()
    if digest(batches.CACHE/"index.json")!=expected:
        raise ValueError("Unexpected feature cache")
    planner = Planner("eco")
    with model_session("training",planner=planner):
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        parent = runtime.parent()
        engine = Engine(parent.language)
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
        for i,data in enumerate(batches.stream(first),first):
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
