"""Repeat causal prose loss at full precision, preserving the historical MLX result."""
import json
import math
from pathlib import Path

import numpy as np

from axiom_resources import Planner, model_session
from evals import nano36_history as history
from evals.nano36_controls import BASE, KEY, digest, files, public, public_worker, save
from model.nano35 import runtime as parent
from model.nano36 import runtime

REPORT = Path(__file__).with_suffix(".json")


def nll(logits, targets):
    """Use fixed row order and float64 on the host. Bound the temporary exponentials."""
    if (logits.ndim != 2 or not 1 <= len(targets) == len(logits) <= 383
            or targets.ndim != 1 or not np.issubdtype(targets.dtype,np.integer)
            or targets.min() < 0 or targets.max() >= logits.shape[1]):
        raise ValueError("Incorrect causal likelihood inputs")
    values = []
    for start in range(0,len(targets),32):
        block = logits[start:start+32].astype(np.float64)
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite logits")
        block -= block.max(axis=1,keepdims=True)
        target = targets[start:start+32]
        values.extend(np.log(np.exp(block).sum(axis=1))-block[np.arange(len(target)),target])
    return list(map(float,values))


def measure(mx,nn,net,texts,planner):
    values, legacy = [], []
    for row in texts:
        planner.before_load()
        x = mx.array(row[None,:],dtype=mx.int32)
        logits = net(x[:,:-1])[0].astype(mx.float32)
        legacy.append(nn.losses.cross_entropy(logits,x[:,1:]).sum().item())
        values.extend(nll(np.asarray(logits[0]),row[1:]))
    if not all(map(math.isfinite, legacy)):
        raise ValueError("Nonfinite historical loss")
    return dict(targets=len(values),loss=math.fsum(values)/len(values),token_digest=public.digest(values)), legacy


def run():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    data = history.shared.prepare
    paths = [Path(__file__), data.PIN, history.PIN, history.REPORT, parent.PIN,runtime.PIN,
             Path(data.__file__),Path(data.prior.__file__)]
    stamp = files(paths)
    pin = json.loads(history.PIN.read_text())
    expected = json.loads(public_worker.verified(history.RUN/"retention.json",pin["runs"]["retention"]))
    if expected["identity"] != pin["identity"]:
        raise ValueError("Changed retention identity")
    texts = data.prior.encode_prose(data.read()["text_test"],history.worker.nano.Tokenizer())
    lengths = [len(x)-1 for x in texts]
    if len(texts) != 331 or sum(lengths) != 36217 or lengths != expected["run"]["lengths"]:
        raise ValueError("Changed texts")
    planner = Planner("eco")
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        import mlx.nn as nn
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        trials = []
        original = expected["run"]["updated"]
        for name, loader in ((BASE,parent),(KEY,runtime),(KEY,runtime)):
            result, raw = measure(mx,nn,loader.load(),texts,planner)
            changes = [abs(a-b) for a,b in zip(original,raw,strict=True)]
            trials.append(dict(model=name, host=result,mlx_digest=public.digest(raw),
                               differing_from_original_36=sum(x!=0 for x in changes),
                               max_difference=max(changes)))
            print(trials[-1],flush=True)
    if stamp != files(paths):
        raise ValueError("Changed inputs")
    matched = trials[1]["host"] == trials[2]["host"]
    save(REPORT,dict(files=stamp,runs=trials,paragraphs=len(texts),matched=matched,
                     unchanged=trials[0]["host"]==trials[1]["host"]))
    if not matched:
        raise ValueError("Host loss replay differed")


if __name__ == "__main__":
    run()
