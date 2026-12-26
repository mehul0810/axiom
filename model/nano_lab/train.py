"""Compare full and selective vocabulary projection on identical supervised turns."""
from importlib.metadata import version
import json
import math
from pathlib import Path
import time

import numpy as np

from axiom_resources import Planner, model_session
from model.nano.tokenizer import BOS
from model.nano11.sources import digest
from .engine import PARENT_SHA, Projected, initialize, labels
from .prepare import LAB, HERE, load

BATCH = 8
INTERVAL = 100
ARMS = ("dense", "projected")


def rate(step,total):
    warm = min(60, max(1,total//10))
    progress = max(0, (step-warm)/max(1,total-warm))
    return .00012 * min(1., (step+1)/warm) * (.12+.88*(1+math.cos(math.pi*progress))/2)


def signature(total,name):
    from model.nano11.train import ORIGINAL
    return dict(files={f:digest(ORIGINAL/f) for f in
                       ("engine.py","model.py","checkpoint.py","config.json","tokenizer.py","vocab.json")},
                trainer=digest(Path(__file__)), update=digest(HERE/"engine.py"),
                study=digest(HERE/"study.json"), parent=PARENT_SHA, mlx=version("mlx"),
                batch=BATCH, total=total, arm=name)


def verify_start(data,meta,start):
    rows = data[:start*BATCH]
    if (not 0<=start<=meta["spec"]["total"] or len(meta["blocks"])!=math.ceil(start/INTERVAL)
            or meta["targets"]!=int(np.count_nonzero(rows!=BOS))
            or meta["answers"]!=int(labels(rows).sum())):
        raise ValueError("Invalid saved study position")


def train(compare=False):
    import mlx.core as mx
    from model.nano import checkpoint
    from model.nano.engine import Engine

    data = load()
    total = math.ceil(len(data)/BATCH)
    planner = Planner("eco")
    with model_session("training",planner=planner):
        arms = {}
        for name in ARMS if compare else ("projected",):
            folder = LAB/name
            spec = signature(total,name)
            if (folder/"export").exists():
                raise FileExistsError(folder/"export")
            states = folder/"states"
            states.mkdir(parents=True,exist_ok=True)
            e = Projected() if name=="projected" else Engine()
            initialize(e.net)
            mx.eval(e.net.parameters())
            meta = dict(spec=spec,params=e.net.count(),targets=0,answers=0,blocks=[],
                        elapsed=0.,pauses=0,validation=[dict(parent=PARENT_SHA)])
            if any(states.glob("step-*.json")):
                meta = checkpoint.restore(states,e,spec)
                verify_start(data,meta,int(e.opt.step.item()))
            arms[name] = e,meta,states
        for block in range(math.ceil(total/INTERVAL)):
            # Reverse order on alternate blocks to distribute thermal effects.
            for name in list(arms)[::1 if block%2==0 else -1]:
                e,meta,states = arms[name]
                start = int(e.opt.step.item())
                end = min((block+1)*INTERVAL,total)
                if start>=end:
                    continue
                planner.before_load()
                mx.synchronize()
                tick = time.perf_counter()
                values = []
                for i in range(start,end):
                    batch = data[i*BATCH:(i+1)*BATCH]
                    mask = labels(batch)
                    values.append(e.step(batch,mask,rate(i,total)))
                    meta["targets"] += int(np.count_nonzero(batch!=BOS))
                    meta["answers"] += int(mask.sum())
                mx.synchronize()
                duration = time.perf_counter()-tick
                meta["elapsed"] += duration
                rec = dict(step=end,mean_loss=sum(values)/len(values),seconds=duration,
                           targets=meta["targets"], answers=meta["answers"])
                meta["blocks"].append(rec)
                print(name,json.dumps(rec),flush=True)
                if end%500==0 or end==total:
                    checkpoint.save(states,e,meta)
        for name,(e,meta,_) in arms.items():
            verify_start(data,meta,total)
            if e.opt.step.item()!=total:
                raise ValueError("Study incomplete")
            checkpoint.publish(LAB/name/"export",e,meta)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare",action="store_true",help="also train a matched dense control")
    train(parser.parse_args().compare)
