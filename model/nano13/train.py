"""Train only Nano 1.3's residual output layer. The 1.2 tensors never enter AdamW."""
from collections import Counter
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from axiom_resources import Planner,model_session
from model.nano11.sources import digest
from model.nano12 import spans
from . import prepare,runtime,values

BATCH = 96
EPOCHS = 1
STEPS = sum(prepare.QUOTAS.values())//BATCH
TOTAL = STEPS*EPOCHS
STATES = prepare.RUN/"states"


def signature():
    return dict(files=runtime.files(),parent=runtime.PARENT,mlx=version("mlx"),
                curriculum=digest(prepare.HERE/"curriculum.json"),trainer=digest(Path(__file__)),
                batch=BATCH,epochs=EPOCHS,total=TOTAL)


def encode(record):
    from .head import COPY,GENERATE,TYPED
    kind,prompt,answer,*tags = record
    words,ids,flags = spans.features(prompt)
    row = (range(len(words)),ids,flags)
    if kind in prepare.COPY:
        start,end = spans.target(prompt,answer,words)
        return row,COPY,start*values.WIDTH+end-start,None
    if kind in prepare.TYPED:
        return row,TYPED,0,np.asarray(tags[0],np.int32)
    if kind not in prepare.DEFER:
        raise ValueError("Unknown instruction")
    return row,GENERATE,0,None


def pack(batch):
    rows,modes,targets,typed = zip(*batch)
    words,flags,mask = spans.batch(rows)
    tags = np.zeros((*mask.shape,2),np.int32)
    for i,data in enumerate(typed):
        if data is not None:
            tags[i,:len(data)] = data
    labels = np.asarray(list(zip(modes,targets)),np.int32)
    return words,flags,mask,labels,tags


def batches():
    groups = [[],[],[]]
    for record in prepare.load():
        item = encode(record)
        groups[item[1]].append(item)
    take = BATCH//len(groups)
    if any(len(g)!=STEPS*take for g in groups):
        raise ValueError("Unbalanced curriculum")
    rng = random.Random(prepare.SEED)
    for group in groups:
        rng.shuffle(group)
        group.sort(key=lambda row:len(row[0][0]))
    return [pack([item for group in groups for item in group[i:i+take]])
            for i in range(0,len(groups[0]),take)]


def loss(net,words,flags,mask,labels,tags):
    import mlx.nn as nn
    from .head import COPY,TYPED,GENERATE
    mode,span,role,length = net(words,flags,mask)
    action = labels[:,0]
    route = nn.losses.cross_entropy(mode,action)*(1.+(action==GENERATE))
    select = nn.losses.cross_entropy(span,labels[:,1])
    # The many non-output words should not swamp the sparse key and value labels.
    marks = tags[:,:,0]
    use = marks!=values.SKIP
    weights = mask*(.2+.8*use)
    tags_loss = nn.losses.cross_entropy(role,marks)
    size_loss = nn.losses.cross_entropy(length,tags[:,:,1])
    formatted = ((tags_loss+size_loss*use)*weights).sum(axis=1)/weights.sum(axis=1)
    return (route+select*(action==COPY)+2*formatted*(action==TYPED)).mean()


class Engine:
    def __init__(self):
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from .head import Head
        mx.random.seed(prepare.SEED)
        net = self.net = Head()
        opt = self.opt = optim.AdamW(.0015,weight_decay=.02)
        opt.init(net.trainable_parameters())
        mx.eval(net.parameters(),opt.state)
        grad = nn.value_and_grad(net,loss)
        state = [net.state,opt.state]

        def update(words,flags,mask,labels,tags,lr):
            opt.learning_rate = lr
            value,g = grad(net,words,flags,mask,labels,tags)
            g,norm = optim.clip_grad_norm(g,1.)
            opt.update(net,g)
            return value,norm

        self.update = mx.compile(update,inputs=state,outputs=state)

    def step(self,data,i):
        import mlx.core as mx
        words,flags,mask,labels,tags = data
        # Make word dropout reproducible after restoring an epoch boundary.
        draw = np.random.default_rng(prepare.SEED+i).random(words.shape)
        drop = (draw<.25) & (flags[:,:,2]>0)
        # Keep the original three-epoch learning rates through the first pass.
        lr = .0015*min((i+1)/100,1.)*(.55+.45*math.cos(math.pi*i/(3*STEPS)))
        data = (np.where(drop,0,words),flags,mask,labels,tags)
        value,norm = self.update(*map(mx.array,data),mx.array(lr,mx.float32))
        mx.eval(value,norm,self.net.parameters(),self.opt.state)
        if not math.isfinite(value.item()+norm.item()):
            raise ArithmeticError("Nonfinite update")
        return value.item()


def development(net):
    from evals.public_transfer import grade
    data = json.loads((prepare.HERE/"development.json").read_text())
    solved,paired = Counter(),Counter()
    net.eval()
    for a,b in zip(data[::2],data[1::2],strict=True):
        results = []
        for item in (a,b):
            answer = net.span(item["prompt"])
            key = item["answer"]
            case = dict(grade="exact" if isinstance(key,str) else "json",expected=key)
            correct = answer is not None and grade(case,answer)
            solved[item["category"]] += correct
            results.append(correct)
        paired[a["category"]] += all(results)
    net.residual.train()
    return dict(head_only=dict(solved),complete=dict(paired))


def publish(net,engine,meta):
    from model.nano import checkpoint
    with tempfile.TemporaryDirectory(dir=runtime.EXPORT.parent) as tmp:
        folder = Path(tmp)/"export"
        export = dict(meta,head_params=meta["params"],params=net.count())
        checkpoint.publish(folder,SimpleNamespace(net=net,opt=engine.opt),export)
        final = runtime.verify(folder)
        tensors = runtime.verify_parent(runtime.load(folder,final))
        if runtime.EXPORT.exists():
            raise FileExistsError(runtime.EXPORT)
        folder.rename(runtime.EXPORT)
    print("Parent tensors",tensors,"weight digest",final["sha256"],flush=True)


def train():
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from model.nano import checkpoint
    from .head import Decoder
    if runtime.EXPORT.exists():
        raise FileExistsError(runtime.EXPORT)
    data = batches()
    planner = Planner("eco")
    with model_session("training",planner=planner):
        mx.set_memory_limit(6*1024**3)
        mx.set_cache_limit(512*1024**2)
        engine = Engine()
        net = Decoder(runtime.parent(),engine.net)
        spec = signature()
        STATES.mkdir(parents=True,exist_ok=True)
        meta = dict(spec=spec,params=sum(p.size for _,p in tree_flatten(engine.net.parameters())),
                    elapsed=0.,pauses=0,validation=[])
        if any(STATES.glob("step-*.json")):
            meta = checkpoint.restore(STATES,engine,spec)
        first = int(engine.opt.step.item())
        if (first!=len(meta["validation"])*STEPS or first>TOTAL
                or [v["step"] for v in meta["validation"]]!=list(range(STEPS,first+1,STEPS))):
            raise ValueError("Unexpected saved epoch")
        for epoch in range(first//STEPS,EPOCHS):
            order = list(range(STEPS))
            random.Random(prepare.SEED+epoch).shuffle(order)
            losses = []
            tick = time.monotonic()
            for j,k in enumerate(order):
                if j%100==0:
                    planner.before_load()
                losses.append(engine.step(data[k],epoch*STEPS+j))
            meta["elapsed"] += time.monotonic()-tick
            rec = dict(step=int(engine.opt.step.item()),loss=sum(losses)/len(losses),
                       dev=development(net))
            meta["validation"].append(rec)
            print(json.dumps(rec),flush=True)
            checkpoint.save(STATES,engine,meta)
        if int(engine.opt.step.item())!=TOTAL:
            raise ValueError("Incomplete training")
        publish(net,engine,meta)


if __name__=="__main__":
    train()
