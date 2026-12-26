"""Two epochs of response-only adaptation. Original language weights stay installed."""
from collections import Counter
from importlib.metadata import version
import json
import math
from pathlib import Path
from random import Random
import tempfile

import numpy as np

from axiom_resources import Planner,model_session
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest
from model.nano16.language_data import masked
from model.nano_lab.encoding import encode_pairs
from model.nano_lab.engine import EXPORT,PARENT_SHA
from . import prepare

DEST = prepare.RUN/"fitted-v2"
EPOCHS = 2
BATCH = 16
RATE = .00016


def sources():
    return {name:digest(prepare.HERE/name) for name in (
        "train.py","prepare.py","programs.py","program_data.py","calls.py",
        "call_data.py","lookup.py","lookup_data.py")}


def batches(turns,epoch):
    ordered = sorted(turns,key=len)
    starts = list(range(0,len(ordered),BATCH))
    Random(prepare.SEED+epoch).shuffle(starts)
    for start in starts:
        yield masked(ordered[start:start+BATCH])


def validation(mx,nn,model,dev,tok):
    tokens = list(encode_pairs(tok,((q,a) for _,q,a in dev)))
    correct,totals = Counter(),Counter()
    nll = n = 0
    ordered = sorted(range(len(dev)),key=lambda i:len(tokens[i]))
    for start in range(0,len(ordered),BATCH):
        indices = ordered[start:start+BATCH]
        batch,mask = masked([tokens[i] for i in indices])
        rows,steps = np.nonzero(mask)
        h,_ = model.hidden(mx.array(batch[:,:-1]))
        target = mx.array(batch[rows,steps+1])
        output = h[mx.array(rows),mx.array(steps)]@model.embed.weight.astype(model.dtype).T
        logits = output.astype(mx.float32)
        nll += nn.losses.cross_entropy(logits,target).sum().item()
        n += len(rows)
        match = np.ones(len(indices),bool)
        np.logical_and.at(match,rows,np.array(logits.argmax(axis=1)==target))
        for i,ok in zip(indices,match,strict=True):
            kind = dev[i][0]
            totals[kind]+=1
            correct[kind]+=int(ok)
    return dict(exact=dict(correct),total=dict(totals),loss=nll/n,tokens=n)


def fit(mx,model,tok,turns,dev,planner,folder):
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    tail = nn.Module()
    tail.layers = model.layers[-2:]
    tail.norm = model.norm
    base = dict(tree_flatten(tail.parameters()))
    opt = optim.AdamW(RATE,weight_decay=.01)
    opt.init(tail.trainable_parameters())

    def loss(tokens,b,t):
        h,_ = model.hidden(tokens[:,:-1])
        scores = h[b,t]@model.embed.weight.astype(model.dtype).T
        return nn.losses.cross_entropy(scores.astype(mx.float32),tokens[b,t+1]).mean()

    gradient = nn.value_and_grad(tail,loss)
    initial = validation(mx,nn,model,dev,tok)
    print("Before",initial,flush=True)
    history = []
    best = float("inf")
    updates = math.ceil(len(turns)/BATCH)*EPOCHS
    step = 0
    for epoch in range(EPOCHS):
        losses = []
        for tokens,mask in batches(turns,epoch):
            if step%16==0:
                planner.before_load()
            step+=1
            lr = RATE*min(1.,step/32)*(.20+.80*(1+math.cos(math.pi*step/updates))/2)
            opt.learning_rate = lr
            value,g = gradient(mx.array(tokens),*map(mx.array,np.nonzero(mask)))
            g,norm = optim.clip_grad_norm(g,1.)
            opt.update(tail,g)
            mx.eval(value,norm,tail.parameters(),opt.state)
            if not math.isfinite(value.item()+norm.item()):
                raise ArithmeticError("Nonfinite update")
            losses.append(value.item())
            if step%100==0:
                print("Step",step,"of",updates,"mean",round(sum(losses[-100:])/len(losses[-100:]),4),flush=True)
        metrics = validation(mx,nn,model,dev,tok)
        print("Epoch",epoch+1,metrics,flush=True)
        file = folder/f"epoch{epoch+1}.safetensors"
        tail.save_weights(str(file))
        history.append(dict(epoch=epoch+1,dev=metrics,sha256=digest(file),
                            mean_loss=sum(losses)/len(losses)))
        if metrics["loss"]<best:
            best = metrics["loss"]
            selected = epoch+1
    final = dict(tree_flatten(tail.parameters()))
    if (step!=updates or opt.step.item()!=updates or best>=initial["loss"]
            or not all(mx.isfinite(v).all().item() for v in final.values())):
        raise ValueError("Incomplete or unsuccessful development trial")
    changed = [k for k,v in base.items() if not mx.array_equal(v,final[k]).item()]
    if len(changed)!=len(base):
        raise ValueError("Some target tensors received no update")
    return dict(updates=step,epochs=history,initial=initial,selected=selected,
                parameters=sum(a.size for a in final.values()),tensors=len(changed),peak_rate=RATE)


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    prepare.RUN.mkdir(parents=True,exist_ok=True)
    tok = Tokenizer()
    frozen = sources()
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as tmp:
        folder = Path(tmp)/"model"
        folder.mkdir()
        turns,dev,data = prepare.collect(folder,tok)
        print("Screened mixture",data,flush=True)
        planner = Planner("eco")
        with model_session("training",planner=planner):
            import mlx.core as mx
            from model.nano.model import Decoder
            mx.set_default_device(mx.gpu)
            mx.set_memory_limit(5*1024**3)
            mx.set_cache_limit(512*1024**2)
            weights = EXPORT/"model.safetensors"
            if digest(weights)!=PARENT_SHA:
                raise ValueError("Unexpected generator")
            model = Decoder("fp16")
            model.load_weights(str(weights),strict=True)
            mx.eval(model.parameters())
            info = fit(mx,model,tok,turns,dev,planner,folder)
        if digest(weights)!=PARENT_SHA or sources()!=frozen:
            raise ValueError("Training inputs changed")
        record = dict(sources=frozen,data=data,training=info,mlx=version("mlx"),parent=PARENT_SHA)
        (folder/"meta.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
        folder.rename(DEST)


if __name__=="__main__":
    main()
