"""Matched full-network reading updates. Training receives no evaluation responses."""
from importlib.metadata import version
import json
import math
from pathlib import Path
import tempfile
import time

from axiom_resources import Planner, model_session
from evals.nano20_language import measure
from model.nano.tokenizer import ASSISTANT, Tokenizer
from model.nano11.sources import digest
from model.nano16.language_data import masked
from model.nano18.train import validation
from model.nano19.train import PEAK, rate
from model.nano20 import pretrain
from model.nano21 import runtime as parent
from model.nano25 import train as old
from model.nano_lab import budget, storage
from model.nano_lab.encoding import encode_pairs
from . import prepare

SHORT = prepare.RUN / "matched"
PIN = prepare.HERE / "matched.json"
START = parent.EXPORT / parent.WEIGHTS
SEEDS = (old.SEED, 2602)


def environment():
    paths = [Path(__file__), prepare.DATA, prepare.controls.PINS, parent.PIN, old.PIN]
    paths += [Path(module.__file__) for module in (pretrain, old, budget, storage)]
    paths.extend(prepare.HERE.parent / s for s in ("nano25/network.py", "nano/model.py",
                 "nano_lab/encoding.py", "nano_lab/engine.py", "nano16/language_data.py",
                 "nano19/train.py", "nano18/train.py", "nano15/protection.py"))
    return dict(parent=parent.verify(raw=True)["weights"], mlx=version("mlx"),
                files=prepare.files(paths), data=prepare.sources())


def dev_rows(tok, turns):
    rows = []
    for i, ids in enumerate(encode_pairs(tok, ((q, a) for _, q, a in turns))):
        seq = ids.tolist()
        rows.append((i, "dev", seq.index(ASSISTANT)+1, seq))
    return sorted(rows, key=lambda r: len(r[-1]))


def evaluate(mx, nn, planner, net, pool, original=None):
    tok = Tokenizer()
    guard = measure(mx, net, dev_rows(tok, pool["guard"]), planner)
    reading = measure(mx, net, dev_rows(tok, pool["dev"]), planner)
    result = validation(mx, nn, net, pool["dev"], tok)
    if len(reading) != sum(result["exact"].values()) or not math.isfinite(result["loss"]):
        raise ValueError("Development scores disagree")
    baseline = guard if original is None else set(original["correct_guard"])
    return dict(exact=len(reading), pairs=sum(i in reading and i+1 in reading
                    for i in range(0, len(pool["dev"]), 2)), total=len(pool["dev"]),
                missing=sum(pool["dev"][i][2] == "unknown" for i in reading),
                loss=result["loss"], guard=len(guard), gains=len(guard-baseline),
                losses=len(baseline-guard), correct_guard=sorted(guard))


def priority(dev):
    return (dev["losses"] != 0, -dev["pairs"], -dev["exact"], dev["losses"], dev["loss"])


def update(mx, planner, rows, reading_count, seed, path):
    from model.nano25.network import Trainer
    storage.require_space(prepare.RUN, START.stat().st_size)
    trainer = Trainer(START, "full", seed)
    original = pretrain.state(mx, trainer.teacher)
    steps = list(budget.schedule([len(r) for r in rows], batch=old.BATCH, epochs=old.EPOCHS, seed=seed))
    if seed == old.SEED and [idx for _, idx in steps] != list(old.batches(rows)):
        raise ValueError("Batch schedule changed")
    targets = padded = 0
    mx.reset_peak_memory()
    start = time.monotonic()
    for step, (_, group) in enumerate(steps, 1):
        if step % 16 == 1:
            planner.before_load()
        x, mask = masked([rows[i] for i in group])
        loss = trainer.step(x, mask, [i >= reading_count for i in group],
                            rate(step, len(steps)) * old.RATES["full"] / PEAK)
        targets += int(mask.sum())
        padded += x.size
        if step == 1 or step % 80 == 0:
            print(path.stem, step, "of", len(steps), "loss", round(loss, 4), "targets", targets, flush=True)
    elapsed = time.monotonic() - start
    if trainer.opt.step.item() != len(steps) or targets != 139418 or len(steps) != 432:
        raise ValueError("Unexpected matched budget")
    sha = pretrain.checkpoint(mx, trainer.net, original, path)
    return dict(seed=seed, targets=targets, steps=len(steps), sha256=sha,
                padded=padded, seconds=elapsed, trainable=trainer.count, peak_bytes=mx.get_peak_memory())


def read():
    record = json.loads(PIN.read_text())
    if record["identity"] != environment() or record != json.loads((SHORT / "record.json").read_text()):
        raise ValueError("Changed matched experiment")
    if set(record["runs"]) != {f"{arm}-{seed}" for arm in ("control", "diverse") for seed in SEEDS}:
        raise ValueError("Incomplete fits")
    for name, row in record["runs"].items():
        if digest(checkpoint(name)) != row["sha256"] or row["targets"] != 139418 or row["steps"] != 432:
            raise ValueError("Unmatched budgets or changed weights")
    return record


def checkpoint(name):
    if name == f"control-{old.SEED}":
        return old.FIT / "full.safetensors"
    return SHORT / (name + ".safetensors")


def main():
    if PIN.exists() or SHORT.exists():
        raise FileExistsError(SHORT)
    if not prepare.controls.PINS.exists():
        raise ValueError("Seal control answers first")
    original = old.verify()
    identity = environment()
    pool = prepare.read()
    if prepare.build() != json.loads(prepare.DATA.read_text()):
        raise ValueError("Reading subset could not be reproduced")
    if identity["parent"] != original["identity"]["parent"]:
        raise ValueError("Changed parent")
    storage.require_space(prepare.RUN, START.stat().st_size * 3)
    planner, tok = Planner("eco"), Tokenizer()
    arms = {k: list(encode_pairs(tok, ((q, a) for _, q, a in pool[k]+pool["replay"])))
            for k in ("control", "diverse")}
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as staging:
        folder = Path(staging)
        with model_session("training", planner=planner):
            import mlx.core as mx
            import mlx.nn as nn
            from model.nano21 import apple
            mx.set_default_device(mx.gpu)
            def assess(path, sha, baseline=None):
                net = apple.language(path, sha, compact=False)
                return evaluate(mx, nn, planner, net, pool, baseline)
            before = assess(START, identity["parent"])
            runs = {}
            for seed in SEEDS:
                for kind in arms:
                    name = f"{kind}-{seed}"
                    if kind == "control" and seed == old.SEED:
                        path = checkpoint(name)
                        info = original["arms"]["full"]
                        report = budget.profile(pool["control"]+pool["replay"], seed=seed,
                                                batch=old.BATCH, epochs=old.EPOCHS)
                        row = dict(seed=seed, reused=True, padded=report["padded_positions"],
                                   **{k: info[k] for k in ("sha256", "targets", "steps", "seconds")})
                    else:
                        path = folder / (name + ".safetensors")
                        row = update(mx, planner, arms[kind], prepare.N, seed, path)
                    row["dev"] = assess(path, row["sha256"], before)
                    runs[name] = row
                    print(name, {k: row["dev"][k] for k in ("exact","pairs","losses","loss")}, flush=True)
        record = dict(identity=identity, before=before, runs=runs)
        if identity != environment():
            raise ValueError("Inputs changed during training")
        (folder / "record.json").write_text(json.dumps(record, indent=2))
        folder.rename(SHORT)
    prepare.save(PIN, record)
    read()


if __name__ == "__main__":
    main()
