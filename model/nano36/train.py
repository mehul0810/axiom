"""Deterministic training with independent reruns and immutable final weights."""
import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from axiom_resources import Planner, model_session
from evals import public, nano36_gradients
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano31 import train as optimizer
from model.nano35 import runtime as parent
from model.nano_lab import budget, storage
from . import features, prepare

FIT = prepare.RUN/"fit"
MODEL, SPEC = FIT/"model.safetensors", FIT/"lexicon.json"
PIN, PROOF = prepare.HERE/"fit.json", prepare.HERE/"reproduction.json"
BATCH, EPOCHS, RATE = 64, 8, .0015
SEEDS = (prepare.SEED,prepare.SEED+1)
STEPS = 32


def identity():
    diagnostic = json.loads(nano36_gradients.PIN.read_text())
    if (diagnostic["changed"] or diagnostic["distinct"] != 1 or diagnostic["repeats"] < 6
            or not diagnostic["forward_equal"] or diagnostic["leaves"] != 42
            or any(digest(prepare.ROOT/name) != sha for name,sha in diagnostic["files"].items())):
        raise ValueError("Gradient check missing or changed")
    paths = [prepare.PLAN, prepare.PIN, Path(__file__), Path(prepare.__file__), Path(features.__file__),
             Path(optimizer.__file__), Path(budget.__file__), parent.PIN, Path(parent.__file__),
             prepare.HERE/"embedding.py", prepare.HERE/"network.py", prepare.ROOT/"model/nano32/network.py",
             nano36_gradients.PIN]
    return dict(files=prepare.files(paths), parent=parent.verify()["weights"], seed=prepare.SEED,
                batch=BATCH, epochs=EPOCHS, peak=RATE, mlx=version("mlx"), numpy=np.__version__)


def fit(mx,planner,encoded,spec,seed,folder,probe=False):
    from .network import Encoder
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = Encoder(spec)
    mx.eval(model.parameters())
    step, opt = optimizer.fit_step(mx, SimpleNamespace(update=model))
    lengths = [len(x[0]) for x in encoded]
    order = list(budget.schedule(lengths,batch=BATCH,epochs=EPOCHS,seed=seed))
    losses, curve = [], []
    positions = 0
    for i,(epoch,idx) in enumerate(order):
        if i%16 == 0:
            planner.before_load()
        arrays = features.batch([encoded[k] for k in idx],rng)
        positions += sum(lengths[j] for j in idx)
        rate = RATE*min(1.,(i+1)/120)*(.55+.45*math.cos(math.pi*i/len(order)))
        loss, norm = step(mx.array(rate), *(mx.array(a) for a in arrays))
        mx.eval(loss, norm, model.parameters())
        if not math.isfinite(loss.item()+norm.item()):
            raise ValueError("Nonfinite optimizer step")
        losses.append(loss.item())
        if i+1 == STEPS and probe:
            break
        if i+1 == len(order) or order[i+1][0] != epoch:
            start = curve[-1]["steps"] if curve else 0
            segment = losses[start:]
            curve.append(dict(epoch=epoch+1, steps=i+1, positions=positions,
                              loss=sum(segment)/len(segment), sequence=public.digest(segment)))
            print(curve[-1],flush=True)
    mx.eval(opt.state)
    if opt.step.item() != (STEPS if probe else len(order)):
        raise ValueError("Wrong update count")
    path = folder/("probe.safetensors" if probe else MODEL.name)
    model.save_weights(str(path))
    return dict(seed=seed,steps=len(losses),order=public.digest(order[:len(losses)]),
                losses=public.digest(losses),curve=curve,weights=digest(path),parameters=model.count())


def run(mx,planner,rows,spec,folder):
    probes = []
    for seed in SEEDS:
        first = fit(mx,planner,rows,spec,seed,folder,True)
        if first != fit(mx,planner,rows,spec,seed,folder,True):
            raise ValueError(f"Unstable short fit at seed {seed}")
        print("Matched",STEPS,"steps at seed",seed,first["weights"],flush=True)
        probes.append(first)
    mx.reset_peak_memory()
    start = perf_counter()
    result = fit(mx,planner,rows,spec,prepare.SEED,folder)
    elapsed = perf_counter()-start
    save(folder/SPEC.name,spec)
    return dict(short=probes, full=result, lexicon=digest(folder/SPEC.name),
                bytes=sum((folder/p.name).stat().st_size for p in (MODEL,SPEC)),
                metrics=dict(seconds=elapsed,peak_mlx_bytes=mx.get_peak_memory()))


def exact(first,second):
    def stable(x):
        return {k:v for k,v in x.items() if k != "metrics"}
    if stable(first) != stable(second):
        raise ValueError("Independent fit differed. Do not evaluate or promote.")


def main(reproduce=False):
    if not reproduce and (PIN.exists() or FIT.exists()):
        raise FileExistsError("Refusing to overwrite the first fit")
    if reproduce and (not PIN.exists() or PROOF.exists()):
        raise FileExistsError("Expected an unconfirmed first fit")
    stamp = identity()
    storage.require_space(prepare.RUN,128*1024**2)
    data = prepare.load()
    spec = features.lexicon(data)
    rows = features.encode(data,spec)
    print("Encoded",len(rows),flush=True)
    planner = Planner("eco")
    with TemporaryDirectory(dir=prepare.RUN) as tmp:
        folder = Path(tmp)
        with model_session("training",planner=planner):
            import mlx.core as mx
            mx.set_default_device(mx.gpu)
            mx.set_memory_limit(7*1024**3)
            mx.set_cache_limit(512*1024**2)
            result = run(mx,planner,rows,spec,folder)
        if stamp != identity():
            raise ValueError("Changed training inputs")
        result["identity"] = stamp
        print("Fit weights",result["full"]["weights"],"losses",result["full"]["losses"],flush=True)
        if reproduce:
            original = json.loads(PIN.read_text())
            exact(original,result)
            if digest(MODEL) != result["full"]["weights"] or digest(SPEC) != result["lexicon"]:
                raise ValueError("Original artifacts changed")
            save(PROOF,dict(first=digest(PIN),match=True,weights=digest(MODEL),losses=result["full"]["losses"],
                            order=result["full"]["order"],metrics=result["metrics"]))
            print("Exact reproduction verified")
        else:
            stage = folder/"fit"
            stage.mkdir()
            for p in (MODEL,SPEC):
                (folder/p.name).rename(stage/p.name)
            save(stage/"record.json",result)
            stage.rename(FIT)
            save(PIN,result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduce",action="store_true")
    main(**vars(parser.parse_args()))
