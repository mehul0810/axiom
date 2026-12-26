"""Local 100M experiment. No continuation into the larger campaign by default."""
import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
import time

import numpy as np

from axiom_resources import Planner, model_session
from model.nano.data import BASE
from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER
from .collect import QUOTAS, RUN
from .prepare import DATA, STAGES
from .sources import digest

HERE = Path(__file__).parent
ORIGINAL = HERE.parent/"nano"
EXPORT = BASE/"1.1"
BUDGET = 2048


def weights(batch, prompt=.25):
    # Roles delimit individual turns. Unconditional prose uses full loss.
    start = (batch==USER).astype(np.int8)
    span = np.cumsum(start-(batch==ASSISTANT),axis=1)
    mask = (span[:,:-1]==1) | (batch[:,1:]==USER)
    return np.where(batch[:,1:]==BOS,0.,np.where(mask,prompt,1.)).astype(np.float32)


def checked_data(manifest):
    if (manifest["excluded_prompts"]!=598 or
            manifest["preparation"]!=digest(HERE/"prepare.py")):
        raise ValueError("Unexpected data preparation")
    result = {}
    for name in [*(f"train-{w}" for w in STAGES),*(f"dev-{k}" for k in QUOTAS)]:
        path = DATA/(name+".npy")
        if manifest["files"][path.name]!=digest(path):
            raise ValueError(f"Corrupt data: {name}")
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if a.dtype!=np.uint16 or a.ndim!=2 or a.shape[1]-1 not in STAGES or not len(a):
            raise ValueError(f"Malformed: {name}")
        result[name] = a
    for w,shares in STAGES.items():
        a = result[f"train-{w}"]
        count = int(np.count_nonzero(a!=BOS))
        if (a.shape[1]!=w+1 or count!=manifest["stages"][str(w)]["targets"]
                or not 0<=count-sum(shares)*10**6<len(shares)*(w+1)):
            raise ValueError("Unexpected stage budget")
    return result


def schedule(data):
    steps = []
    for w in STAGES:
        block = BUDGET//w
        rows = data[f"train-{w}"]
        for i in range(0,len(rows),block):
            steps.append((w,i,min(i+block,len(rows))))
    return steps


def verify_progress(data, steps, start, meta):
    if start==0:
        return
    if not 0<start<=len(steps):
        raise ValueError("Step outside curriculum")
    completed = {width:hi for width,_,hi in steps[:start]}
    expected = sum(int(np.count_nonzero(data[f"train-{w}"][:n]!=BOS)) for w,n in completed.items())
    last = meta["validation"][-1]
    if (meta["targets"]!=expected or last["step"]!=start or last["targets"]!=expected):
        raise ValueError("Saved training position differs from curriculum")
    if completed.get(256)==len(data["train-256"]) and meta.get("hold") is not False:
        raise ValueError("Missing or failed foundation gate")


def training_spec(total):
    files = {name:digest(ORIGINAL/name) for name in
             ("model.py","engine.py","tokenizer.py","checkpoint.py","config.json","vocab.json")}
    return dict(files=files, trainer=digest(Path(__file__)), mlx=version("mlx"),
                manifest=digest(DATA/"manifest.json"), budget=BUDGET, total=total)


def run(stop=None):
    import mlx.core as mx
    from model.nano import checkpoint
    from model.nano.engine import Engine, loss, rate

    manifest = json.loads((DATA/"manifest.json").read_text())
    if manifest!=json.loads((HERE/"experiment.json").read_text()):
        raise ValueError("Unpinned experiment data")
    data = checked_data(manifest)
    steps = schedule(data)
    spec = training_spec(len(steps))
    states = RUN/"states"
    states.mkdir(exist_ok=True)
    planner = Planner("eco")
    with model_session("training", planner=planner):
        if EXPORT.exists():
            raise FileExistsError(EXPORT)
        engine = Engine()
        meta = dict(spec=spec, params=engine.net.count(), elapsed=0, pauses=0,
                    validation=[], targets=0)
        if any(states.glob("step-*.json")):
            meta = checkpoint.restore(states, engine, spec)
        start = int(engine.opt.step.item())
        verify_progress(data,steps,start,meta)
        if meta["params"]!=65389057:
            raise ValueError("Wrong model")
        print("starting", start, "of",len(steps), "targets",meta["targets"],flush=True)

        def validate(step, full=False):
            metrics = {}
            for k in QUOTAS:
                rows = data[f"dev-{k}"]
                size = BUDGET//(rows.shape[1]-1)
                weighted = count = 0
                for offset in range(0,len(rows) if full else 1,size):
                    batch = rows[offset:offset+size]
                    mask = weights(batch,0.)
                    value = loss(engine.net,mx.array(batch),mx.array(mask)).item()
                    if not math.isfinite(value):
                        raise ArithmeticError("Invalid development loss")
                    n = int(mask.sum())
                    weighted += value*n
                    count += n
                metrics[k] = round(weighted/count,6)
            entry = dict(step=step,targets=meta["targets"],loss=metrics,
                         full=full,mean=sum(metrics.values())/len(metrics))
            meta["validation"].append(entry)
            print(json.dumps(entry),flush=True)

        if not start:
            validate(0,full=True)
        if meta.get("hold"):
            raise ValueError("Development gate failed. Review the saved checkpoint.")
        tick = time.monotonic()
        for i in range(start,min(stop or len(steps),len(steps))):
            w,lo,hi = steps[i]
            batch = data[f"train-{w}"][lo:hi]
            step = i+1
            value = engine.step(batch,weights(batch, .5 if w==256 else .2),rate(i,len(steps)))
            meta["targets"]+=int(np.count_nonzero(batch!=BOS))
            boundary = step==len(steps) or steps[step][0]!=w
            if step%100==0 or step==start+5:
                print(step,w,meta["targets"],round(value,4),round(time.monotonic()-tick,1),flush=True)
            if step%1000==0 or step in (25,stop) or boundary:
                validate(step,full=boundary)
                now = time.monotonic()
                meta["elapsed"]+=now-tick
                tick=now
                # The foundation pilot must improve on random initialization
                # in both educational prose and the mixed development set.
                if boundary and w==256:
                    base,last = meta["validation"][0],meta["validation"][-1]
                    meta["hold"] = (last["mean"]>=base["mean"] or
                                    last["loss"]["education"]>=base["loss"]["education"])
                checkpoint.save(states,engine,meta)
                if meta.get("hold"):
                    raise ValueError("Foundation loss failed to improve")
            if step%100==0:
                planner.before_load()
        if engine.opt.step.item()==len(steps):
            if meta["targets"]!=sum(v["targets"] for v in manifest["stages"].values()):
                raise ValueError("Target count mismatch")
            checkpoint.publish(EXPORT,engine,meta)
            print("Exported",EXPORT,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stop",type=int)
    args = parser.parse_args()
    if args.stop is not None and args.stop<1:
        parser.error("Expected positive step")
    run(args.stop)
