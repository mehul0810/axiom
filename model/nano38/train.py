"""Train the two registered base arms. No evaluation material enters optimization."""
import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

from axiom_resources import Planner, model_session
from evals import public
from evals.nano12_controls import save
from model.nano.tokenizer import ASSISTANT
from model.nano11.sources import digest
from model.nano31 import runtime as base, train as optimizer
from model.nano37 import runtime as baseline
from model.nano_lab import storage
from . import prepare, learning

PIN = prepare.HERE/"fit.json"
PROOF = prepare.HERE/"reproduction.json"
ARM = ("last_two","full")
FIT = prepare.RUN/"fit"


def identity():
    paths = [prepare.PIN, prepare.PLAN, Path(__file__), Path(learning.__file__), prepare.HERE/"network.py",
             base.PIN, baseline.PIN, Path(optimizer.__file__), prepare.ROOT/"model/nano36/embedding.py"]
    first, parent = base.verify(), baseline.verify()
    if parent["parent"]!=first["weights"] or prepare.sources()!=json.loads(prepare.PIN.read_text())["files"]:
        raise ValueError("Changed base or admission")
    return dict(files=prepare.files(paths),base=first["weights"],baseline=parent["weights"],
                mlx=version("mlx"),numpy=np.__version__,seed=prepare.SEED,
                peak=learning.PEAK,capacity=learning.CAP)


def measure(mx, planner, model, data, reference=None):
    model.eval()
    hits = {}
    losses, n = [], 0
    for name in ("article","tasks","guard","text"):
        rows = data[name]
        passed = []
        for j,(width,indices) in enumerate(learning.schedule(rows)):
            if j%16==0:
                planner.before_load()
            x,_,_,_ = learning.batch(rows,width,indices)
            y = mx.array(x[:,1:])
            ids = mx.array(x[:,:-1])
            if name=="text":
                # Sum in fixed order without the inference scatter-add.
                probs = np.asarray(model.probabilities(ids,y))[x[:,1:]!=prepare.BOS]
                losses.extend(-np.log(probs.astype(np.float64).clip(min=1e-30)))
                n += len(probs)
            else:
                logits,_ = model._decode(ids)
                ok = np.array(mx.argmax(logits,axis=-1))==x[:,1:]
                for i,flags in zip(indices,ok,strict=True):
                    start = int(np.flatnonzero(rows[i]==ASSISTANT).item())
                    if flags[start:len(rows[i])-1].all():
                        passed.append(i)
        hits[name] = sorted(passed)
    if n!=55022 or not math.isfinite(sum(losses)):
        raise ValueError("Incomplete prose measurement")
    guard = set(hits["guard"])
    prev = guard if reference is None else reference
    return dict(article=len(hits["article"]),tasks=len(hits["tasks"]),guard=len(guard),
                lost=len(prev-guard),gained=len(guard-prev),digest=public.digest(hits),
                loss=math.fsum(losses)/n), guard


def run(mx,planner,arm,rows,order,path,short=False):
    from types import SimpleNamespace
    from .network import Language
    mx.random.seed(prepare.SEED)
    model = Language(arm)
    model.train()
    step,opt = optimizer.fit_step(mx,SimpleNamespace(update=model))
    mx.eval(model.parameters(),opt.state)
    mx.reset_peak_memory()
    start = perf_counter()
    losses, curve = [], []
    targets = answers = 0
    schedule = order[:learning.STEPS] if short else order
    for i,(width,indices) in enumerate(schedule,1):
        if i%12==1:
            planner.before_load()
        x,w,n,m = learning.batch(rows,width,indices)
        loss,norm = step(mx.array(learning.rate(i,len(order)),mx.float32),mx.array(x),mx.array(w))
        mx.eval(loss,norm,model.parameters(),opt.state)
        if not math.isfinite(loss.item()+norm.item()):
            raise ValueError("Nonfinite gradient or loss")
        targets += n
        answers += m
        losses.append(loss.item())
        if not short and (i in (1,20) or i%100==0 or i==len(order)):
            curve.append(dict(step=i,targets=targets,mean_loss=math.fsum(losses)/i))
            print(arm,i,"of",len(order),targets,"targets",round(losses[-1],4),
                  round(perf_counter()-start,1),"seconds",flush=True)
    seconds = perf_counter()-start
    if opt.step.item()!=len(schedule):
        raise ValueError("Wrong optimizer count")
    model.save(path)
    result = dict(steps=len(schedule),order=public.digest(schedule),weights=digest(path),
                  bytes=path.stat().st_size,parameters=model.count(),curve=curve,losses=public.digest(losses),
                  targets=targets,answer_targets=answers)
    return result,dict(seconds=seconds,peak_mlx_bytes=mx.get_peak_memory())


def validate_budget(stats):
    groups = json.loads(prepare.PIN.read_text())["groups"]
    if any(stats[key]!=sum(row[key] for row in groups.values()) for key in ("targets","answer_targets")):
        raise ValueError("Training schedule skipped targets")


def fit(mx, planner, arm, data, order, folder, before, guard, probe_only=False):
    from .network import Language
    path = folder/"model.safetensors"
    short,_ = run(mx,planner,arm,data["train"],order,path,True)
    again,_ = run(mx,planner,arm,data["train"],order,path,True)
    print(arm,"probe",short["targets"],short["weights"],short==again,flush=True)
    if short!=again:
        raise ValueError("Short repeat changed")
    if probe_only:
        return
    result,metrics = run(mx,planner,arm,data["train"],order,path)
    validate_budget(result)
    model = Language(arm)
    model.restore(path)
    after,_ = measure(mx,planner,model,data,guard)
    print(arm,"development",after,flush=True)
    return dict(result,probe=short,before=before,after=after,metrics=metrics)


def execute(probe=False,reproduce=False):
    if not probe and (PROOF.exists() or PIN.exists()!=reproduce):
        raise FileExistsError("Cannot replace a completed fit")
    stamp = identity()
    storage.require_space(prepare.RUN,1200*1024**2)
    data = prepare.load()
    order = learning.schedule(data["train"])
    print("Matched schedule",len(order),public.digest(order),flush=True)
    planner = Planner("eco")
    FIT.mkdir(mode=0o700,exist_ok=True)
    with model_session("training",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        from .network import Language
        before,guard = (None,None) if probe else measure(mx,planner,Language("last_two"),data)
        print("Frozen",before,flush=True)
        if reproduce:
            record = json.loads(PIN.read_text())
            key = learning.choose(record["arms"])
            if record["identity"]!=stamp or key!=record["selected"]:
                raise ValueError("Changed first fit")
            with tempfile.TemporaryDirectory(dir=FIT) as tmp:
                repeat = fit(mx,planner,key,data,order,Path(tmp),before,guard)
            original = record["arms"][key]
            if (set(original)!=set(repeat) or any(repeat[k]!=original[k] for k in repeat if k!="metrics")
                    or digest(FIT/key/"model.safetensors")!=repeat["weights"] or identity()!=stamp):
                raise ValueError("Independent fit differed")
            save(PROOF,dict(first=digest(PIN),match=True,**repeat))
            print("Independent reproduction verified",key,repeat["weights"])
            return
        arms = {}
        for arm in ARM:
            path = FIT/arm
            if not probe and path.exists():
                local = json.loads((path/"record.json").read_text())
                info = local["arm"]
                if (local["identity"]!=stamp or local["name"]!=arm or info["before"]!=before
                        or digest(path/"model.safetensors")!=info["weights"] or info["order"]!=public.digest(order)):
                    raise ValueError("Mismatched partial fit")
                validate_budget(info)
                arms[arm] = info
                continue
            with tempfile.TemporaryDirectory(dir=FIT) as tmp:
                stage = Path(tmp)/arm
                stage.mkdir()
                result = fit(mx,planner,arm,data,order,stage,before,guard,probe)
                if not probe:
                    if stamp!=identity():
                        raise ValueError("Training input changed")
                    save(stage/"record.json",dict(name=arm,identity=stamp,arm=result))
                    stage.rename(path)
                    arms[arm] = result
        if not probe:
            key = learning.choose(arms)
            save(PIN,dict(identity=stamp,selected=key,arms=arms))
            print("Selected",key,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--probe",action="store_true")
    actions.add_argument("--reproduce",action="store_true")
    execute(**vars(parser.parse_args()))
