"""Run identical short fits before a full, fixed-schedule MLX training run."""
import math
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from evals import public
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano31 import train as optimizer
from model.nano_lab import budget


@dataclass(frozen=True)
class Schedule:
    encoder: type
    features: object
    batch: int
    epochs: int
    rate: float
    seeds: tuple
    probe_steps: int
    model: Path
    spec: Path


def fit(plan,mx,planner,encoded,spec,seed,folder,probe=False):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = plan.encoder(spec)
    mx.eval(model.parameters())
    step, opt = optimizer.fit_step(mx, SimpleNamespace(update=model))
    lengths = [len(x[0]) for x in encoded]
    order = list(budget.schedule(lengths,batch=plan.batch,epochs=plan.epochs,seed=seed))
    losses, curve = [], []
    positions = 0
    for i,(epoch,idx) in enumerate(order):
        if i%16 == 0:
            planner.before_load()
        arrays = plan.features.batch([encoded[k] for k in idx],rng)
        positions += sum(lengths[j] for j in idx)
        rate = plan.rate*min(1.,(i+1)/120)*(.55+.45*math.cos(math.pi*i/len(order)))
        loss, norm = step(mx.array(rate), *(mx.array(a) for a in arrays))
        mx.eval(loss, norm, model.parameters())
        if not math.isfinite(loss.item()+norm.item()):
            raise ValueError("Nonfinite optimizer step")
        losses.append(loss.item())
        if i+1 == plan.probe_steps and probe:
            break
        if i+1 == len(order) or order[i+1][0] != epoch:
            start = curve[-1]["steps"] if curve else 0
            segment = losses[start:]
            curve.append(dict(epoch=epoch+1, steps=i+1, positions=positions,
                              loss=sum(segment)/len(segment), sequence=public.digest(segment)))
            print(curve[-1],flush=True)
    mx.eval(opt.state)
    if opt.step.item() != (plan.probe_steps if probe else len(order)):
        raise ValueError("Wrong update count")
    path = folder/("probe.safetensors" if probe else plan.model.name)
    model.save_weights(str(path))
    return dict(seed=seed,steps=len(losses),order=public.digest(order[:len(losses)]),
                losses=public.digest(losses),curve=curve,weights=digest(path),parameters=model.count())


def run(plan,mx,planner,rows,spec,folder):
    probes = []
    for seed in plan.seeds:
        first = fit(plan,mx,planner,rows,spec,seed,folder,True)
        if first != fit(plan,mx,planner,rows,spec,seed,folder,True):
            raise ValueError(f"Unstable short fit at seed {seed}")
        print("Matched",plan.probe_steps,"steps at seed",seed,first["weights"],flush=True)
        probes.append(first)
    mx.reset_peak_memory()
    start = perf_counter()
    result = fit(plan,mx,planner,rows,spec,plan.seeds[0],folder)
    elapsed = perf_counter()-start
    save(folder/plan.spec.name,spec)
    return dict(short=probes, full=result, lexicon=digest(folder/plan.spec.name),
                bytes=sum((folder/p.name).stat().st_size for p in (plan.model,plan.spec)),
                metrics=dict(seconds=elapsed,peak_mlx_bytes=mx.get_peak_memory()))
