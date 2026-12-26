"""Continue Nano's generator on whole, isolated paragraphs, never packed fragments."""
from importlib.metadata import version
import json
import math
from pathlib import Path
from random import Random
import tempfile

import numpy as np

from axiom_resources import Planner,model_session
from model.nano.tokenizer import BOS,EOS
from model.nano11.sources import digest
from model.nano19 import runtime as parent,train as base
from model.nano_lab import engine
from . import corpus

DEST = corpus.RUN/"language"
WEIGHTS = "model.safetensors"
PEAK = .000055
BATCH = 24


def sources():
    return {**base.sources(),"nano20/pretrain.py":digest(Path(__file__)),
            "nano20/corpus.py":digest(Path(corpus.__file__))}


def groups(rows,seed):
    rng = Random(seed)
    order = list(rows)
    rng.shuffle(order)
    order.sort(key=len)
    batches = [order[i:i+BATCH] for i in range(0,len(order),BATCH)]
    rng.shuffle(batches)
    return batches


def batch(rows):
    size = 32*((max(map(len,rows))+31)//32)
    data = np.full((len(rows),size),BOS,dtype=np.int32)
    for i,r in enumerate(rows):
        if (len(r)<3 or r[0]!=BOS or r[-1]!=EOS or
                np.any((r[1:-1]>=BOS)&(r[1:-1]<=BOS+3))):
            raise ValueError("Expected a complete article paragraph")
        data[i,:len(r)] = r
    return data,(data[:,1:]!=BOS).astype(np.float32)


def measure(mx,net,rows):
    total = count = 0
    for group in groups(rows,208):
        x,m = batch(group)
        idx,valid = engine.selection(m)
        loss = engine.projected_loss(net,mx.array(x),mx.array(idx),mx.array(valid)).item()
        n = int(valid.sum())
        total+=loss*n
        count+=n
    if not math.isfinite(total) or count!=sum(len(row)-1 for row in rows):
        raise ValueError("Invalid language validation")
    return dict(tokens=count,loss=total/count)


def state(mx,model):
    from mlx.utils import tree_flatten
    mx.eval(model.parameters())
    flat = dict(tree_flatten(model.parameters()))
    if model.count()!=65389057 or len(flat)!=80:
        raise ValueError("Different architecture")
    return flat


def checkpoint(mx,net,before,path):
    for key,value in state(mx,net).items():
        if not mx.isfinite(value).all().item() or mx.array_equal(before[key],value).item():
            raise ValueError("Nonfinite or unchanged tensor "+key)
    net.save_weights(str(path))
    return digest(path)


def run(mx,planner,rows,dev,folder):
    trainer = engine.Projected()
    net = trainer.net
    net.load_weights(str(parent.EXPORT/parent.WEIGHTS),strict=True)
    original = state(mx,net)
    before = measure(mx,net,dev)
    print("Initial",before,flush=True)
    blocks = groups(rows,2001)
    targets = 0
    for step,block in enumerate(blocks,1):
        if step%20==1:
            planner.before_load()
        x,m = batch(block)
        targets+=int(m.sum())
        loss = trainer.step(x,m,base.rate(step,len(blocks))*PEAK/base.PEAK)
        if step%100==0 or step==1:
            print("Step",step,"of",len(blocks),"targets",targets,"loss",loss,flush=True)
    if trainer.opt.step.item()!=len(blocks) or targets!=sum(len(r)-1 for r in rows):
        raise ValueError("Incomplete training")
    after = measure(mx,net,dev)
    sha = checkpoint(mx,net,original,folder/WEIGHTS)
    return dict(before=before,after=after,steps=len(blocks),targets=targets,sha256=sha,peak=PEAK)


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    parent.verify()
    pinned = digest(parent.PIN)
    code = sources()
    rows,dev,data = corpus.load()
    planner = Planner("eco")
    with tempfile.TemporaryDirectory(dir=corpus.RUN) as staging:
        folder = Path(staging)/"fit"
        folder.mkdir()
        with model_session("training",planner=planner):
            import mlx.core as mx
            mx.set_default_device(mx.gpu)
            stats = run(mx,planner,rows,dev,folder)
        if code!=sources() or digest(parent.PIN)!=pinned or not parent.verify():
            raise ValueError("Training environment changed")
        report = dict(data=data,fit=stats,sources=code,parent=pinned,mlx=version("mlx"))
        (folder/"meta.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
        folder.rename(DEST)
    print(stats)


if __name__=="__main__":
    main()
