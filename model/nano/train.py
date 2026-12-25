"""One deterministic curriculum pass with resumable optimizer and dev loss."""
import argparse
from importlib.metadata import version
import json
import math
import time

import numpy as np

from axiom_resources import Planner, model_session
from .audit import HERE, arrays
from .data import BASE
from .tokenizer import ASSISTANT, BOS, EOS

BATCH = 16


def weights(batch):
    # Each packed turn has one assistant span ending with EOS, inclusive.
    answers = np.cumsum((batch == ASSISTANT).astype(int) - (batch == EOS), axis=1)[:, :-1]
    return np.where(batch[:, 1:] == BOS, 0., np.where(answers, 1., .25)).astype(np.float32)


def train(stop):
    import mlx.core as mx
    from . import checkpoint
    from .engine import Engine, loss, rate

    data = arrays(BASE/"data")
    dev = data["dev"][:64]
    rows = np.concatenate([data["basic"], data["mixed"]])
    total = math.ceil(len(rows)/BATCH)
    spec = dict(files={p.name: checkpoint.digest(p) for p in HERE.iterdir()
                       if p.suffix in (".py", ".json") and p.name != "__main__.py"},
                batch=BATCH, total=total, mlx=version("mlx"))
    folder = BASE/"states"
    folder.mkdir(exist_ok=True)
    planner = Planner("eco")
    with model_session("training", planner=planner):
        engine = Engine()
        meta = dict(spec=spec, params=engine.net.count(), elapsed=0, pauses=0, validation=[])
        if any(folder.glob("step-*.json")):
            meta = checkpoint.restore(folder, engine, spec)
        start = int(engine.opt.step.item())
        if (BASE/"1.0").exists():
            raise FileExistsError("Nano 1.0 already exported")
        clock = time.monotonic()

        def validate(step):
            score = np.mean([loss(engine.net, mx.array(b), mx.array(weights(b))).item()
                             for b in np.split(dev, len(dev)//BATCH)])
            if not math.isfinite(score):
                raise ArithmeticError("Invalid dev loss")
            entry = dict(step=step, dev_loss=float(score),
                         targets=int(np.count_nonzero(rows[:step*BATCH] != BOS)))
            meta["validation"].append(entry)
            print(entry, flush=True)

        if not start:
            validate(0)
        for i in range(start, min(total, stop or total)):
            batch = rows[i*BATCH:(i+1)*BATCH]
            score = engine.step(batch, weights(batch), rate(i, total))
            step = i+1
            if step % 100 == 0 or step == start+5:
                print(step, round(score, 4), round(time.monotonic()-clock, 2), flush=True)
            if step % 250 == 0 or step in (total, stop, 25):
                validate(step)
                now = time.monotonic()
                meta["elapsed"] += now-clock
                clock = now
                checkpoint.save(folder, engine, meta)
            if step % 100 == 0:
                planner.before_load()
        if engine.opt.step.item() == total:
            checkpoint.publish(BASE/"1.0", engine, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stop", type=int, help="save and exit after this absolute step")
    args = parser.parse_args()
    if args.stop is not None and args.stop < 1:
        parser.error("Expected positive step")
    train(args.stop)
