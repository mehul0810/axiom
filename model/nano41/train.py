"""Trust-region continuation using training-only rehearsal and development vetoes."""
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import numpy as np

from evals.nano40 import Arm, read, build, train, worker, digest
from evals.nano40_retention import scores
from model.nano38 import learning
from .data import ROOT, HERE, DATA, PIN, p

BASE = Arm("75")
REPORT = HERE/"fit.json"
FRACTIONS = (1.,.25,1/16,1/64,1/256,1/1024)
LIMITS = (250000,5000000,10000000,15000000,20000000,25000000)


def dataset():
    spec = read(PIN)
    if digest(DATA)!=spec["sha"] or any(digest(p.ROOT/k)!=sha for k,sha in spec["files"].items()):
        raise ValueError("Data changed")
    with np.load(DATA,allow_pickle=False) as z:
        lengths = z["train_lengths"]
        rows = list(np.split(z["train"],lengths.cumsum()[:-1]))
    if len(rows)!=spec["records"] or not 25_000_000<=spec["targets"]<25_000_385:
        raise ValueError("Incomplete data")
    return rows


def stamp():
    return dict(parent=BASE.verify()["weights"],data=digest(PIN),
                files=p.files([Path(__file__), HERE/"PLAN.md", PIN, BASE.fit,
                               p.ROOT/"evals/nano40_retention.py",p.ROOT/"evals/nano40.py",
                               Path(learning.__file__),Path(train.optimizer.__file__)]))


def chunks(rows):
    stages = [[] for _ in LIMITS]
    total = idx = 0
    for width,indices in learning.schedule(rows):
        stages[idx].append((width,indices))
        total += sum(p.targets(rows[i])[0] for i in indices)
        if idx<len(stages)-1 and total>=LIMITS[idx]:
            idx += 1
    if not all(stages) or total!=read(PIN)["targets"]:
        raise ValueError("Invalid schedule")
    return stages


def hits(net,dev):
    return dict(base=scores(net.base,dev),integrated=scores(net,dev))


def protect(reference,dev):
    return {mode:{k:[row for row,correct in zip(dev[k],values,strict=True) if correct]
                  for k,values in panels.items()} for mode,panels in reference.items()}


def losses(net,protected):
    result = {}
    for mode,decoder in (("base",net.base),("integrated",net)):
        values = scores(decoder,protected[mode])
        result[mode] = {k:len(v)-sum(v) for k,v in values.items()}
        if any(result[mode].values()):
            break
    return result


def acceptable(counts):
    return set(counts)=={"base","integrated"} and all(
        set(row)=={"article","guard","tasks"} and all(v==0 for v in row.values())
        for row in counts.values())


def fit(mx,planner,rows,order,model):
    model.train()
    step,opt = train.optimizer.fit_step(mx,SimpleNamespace(update=model))
    mx.eval(model.parameters(),opt.state)
    mx.reset_peak_memory()
    start = perf_counter()
    curve = []
    total = answers = 0
    for i,(width,indices) in enumerate(order,1):
        if i%12==1:
            planner.before_load()
        x,w,n,m = learning.batch(rows,width,indices)
        lr = learning.rate(i,len(order))/2
        loss,norm = step(mx.array(lr,mx.float32),mx.array(x),mx.array(w))
        mx.eval(loss,norm,model.parameters(),opt.state)
        if not math.isfinite(loss.item()+norm.item()):
            raise ValueError("Nonfinite update")
        total += n
        answers += m
        curve.append(loss.item())
        if i%250==0 or i in (1,len(order)):
            print(i,len(order),total,round(loss.item(),4),round(perf_counter()-start),flush=True)
    if opt.step.item()!=len(order):
        raise ValueError("Incomplete stage")
    return dict(steps=len(order),targets=total,answers=answers,losses=train.public.digest(curve),
                order=train.public.digest(order),seconds=perf_counter()-start,peak=mx.get_peak_memory())


def stage(mx,planner,rows,order,previous,protected,index):
    from mlx.utils import tree_flatten
    model,net = build("75")
    net.base = model.restore(previous)
    stats = fit(mx,planner,rows,order,model)
    model.eval()
    before = mx.load(str(previous))
    updated = dict(tree_flatten(model.trainable_parameters()))
    checks = []
    path = ROOT/f"stage-{index}.safetensors"
    for alpha in FRACTIONS:
        if alpha!=1:
            model.load_weights([(k,before[k]+alpha*(v-before[k])) for k,v in updated.items()])
            mx.eval(model.parameters())
        counts = losses(net,protected)
        print("stage",index,alpha,counts,flush=True)
        checks.append(dict(fraction=alpha,losses=counts))
        if acceptable(counts):
            model.save(path)
            return dict(**stats,checks=checks,fraction=alpha,weights=digest(path)),path
    return dict(**stats,checks=checks,fraction=0,weights=digest(previous)),previous


def run():
    import mlx.core as mx
    if REPORT.exists():
        raise FileExistsError(REPORT)
    identity = stamp()
    rows = dataset()
    orders = chunks(rows)
    dev = p.load()
    planner = worker.Planner("eco")
    with worker.model_session("training",planner=planner):
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(9*1024**3)
        mx.set_cache_limit(512*1024**2)
        reference = hits(BASE.load(),dev)
        for mode,groups in reference.items():
            expected = read(p.ROOT/"evals/nano40_retention_75.json")["changes"][mode]
            if any(sum(flags)!=expected[k]["after"] for k,flags in groups.items()):
                raise ValueError("Different baseline")
        protected = protect(reference,dev)
        path = BASE.weights
        records = []
        for index,order in enumerate(orders):
            checkpoint = ROOT/f"stage-{index}.json"
            if checkpoint.exists():
                done = read(checkpoint)
                if done["identity"]!=identity or done["record"]["order"]!=train.public.digest(order):
                    raise ValueError("Different prior stage")
                record = done["record"]
                if record["fraction"]:
                    path = ROOT/f"stage-{index}.safetensors"
            else:
                record,path = stage(mx,planner,rows,order,path,protected,index)
                train.save(checkpoint,dict(identity=identity,record=record))
            if digest(path)!=record["weights"]:
                raise ValueError("Checkpoint changed")
            records.append(record)
            if not index and not record["fraction"]:
                break
        model,net = build("75")
        net.base = model.restore(path)
        after = hits(net,dev)
        from evals.nano40 import compare
        changes = {m:{k:compare(v,after[m][k]) for k,v in panels.items()}
                   for m,panels in reference.items()}
        if any(row["lost"] for panels in changes.values() for row in panels.values()):
            raise ValueError("Reloaded model lost prior successes")
        if stamp()!=identity:
            raise ValueError("Sources changed")
        train.save(REPORT,dict(identity=identity,weights=digest(path),stages=records,
                   changes=changes,targets=sum(r["targets"] for r in records)))
        print("Verified",changes,flush=True)


if __name__=="__main__":
    run()
