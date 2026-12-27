"""Seal and replay Nano 3.0 against Nano 2.9. Omit flags for a read-only CPU recount."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from axiom_resources import Planner, model_session
from evals import nano29_followup as prior, nano30_replay_worker as worker
from evals.nano12_controls import protocol, save
from evals.nano29_collect import refs, public, public_worker, prepare, digest
from model.nano.data import BASE
from model.nano.tokenizer import ASSISTANT, BOS, EOS

KEY = worker.KEY
PIN = refs.HERE / "nano30_replay.json"
REPORT = refs.HERE / "nano30_regression.json"
RUN = BASE / "experiment30" / "replay"


def exact_sequences(mx, net, rows, planner):
    """Match all teacher-forced targets including EOS, using the full decoder's logits."""
    hits = []
    for start in range(0, len(rows), 16):
        planner.before_load()
        chunk = rows[start:start+16]
        width = 32 * ((max(len(r[-1]) for r in chunk) + 31) // 32)
        if width > 2048:
            raise ValueError("Overlong retention sequence")
        # Bound the full vocabulary projection even for the longest examples.
        batch = 4096 // width
        for j in range(0, len(chunk), batch):
            items = chunk[j:j+batch]
            tokens = np.full((len(items), width), BOS, dtype=np.int32)
            for i, (_, _, prefix, seq) in enumerate(items):
                if not 0 < prefix < len(seq) or seq[prefix-1] != ASSISTANT or seq[-1] != EOS:
                    raise ValueError("Malformed retention sequence")
                tokens[i, :len(seq)] = seq
            logits = net(mx.array(tokens[:, :-1]))[0]
            if logits.shape[:2] != tokens[:, :-1].shape:
                raise ValueError("Incomplete teacher-forced logits")
            predictions = logits.argmax(axis=-1).tolist()
            for predicted, (index, _, prefix, seq) in zip(predictions, items, strict=True):
                if predicted[prefix-1:len(seq)-1] == list(seq[prefix:]):
                    hits.append(index)
    return sorted(hits)


def retention():
    from model.nano30 import runtime
    groups = refs.OLD.raw_rows()
    texts = prepare.prior.encode_prose(prepare.read()["text_test"], worker.nano.Tokenizer())
    if len(texts) != 331 or sum(len(s)-1 for s in texts) != 36217:
        raise ValueError("Changed prose controls")
    planner = Planner("eco")
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        import mlx.nn as nn
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        net = runtime.load()
        hits = {k: exact_sequences(mx, net, rows, planner) for k, rows in groups.items()}
        return dict(after=hits, lengths=[len(t)-1 for t in texts],
                    updated=prior.repeat.prior.loss(mx, nn, net, texts, planner))


def identity(rows):
    from model.nano30 import runtime
    modules = (worker, worker.nano, runtime, prior.repeat, prior.repeat.original, prior.repeat.prior,
               prior.transfer, refs.OLD, refs.OLD.old.retention.raw, refs.previous.runner, public_worker)
    paths = [Path(m.__file__) for m in modules]
    paths.extend([Path(__file__), runtime.PIN, prepare.PIN, prior.repeat.PIN, prior.transfer.PINS,
                  prior.REPORT, prior.CHECK])
    paths.extend(prepare.ROOT / name for name in (
        "model/nano/tokenizer.py", "model/nano/model.py", "model/nano30/network.py",
        "model/nano30/PLAN.md", "evals/nano21_worker.py", "evals/nano12_controls.py"))
    return dict(model=worker.identity(), files=prepare.prior.prior.old.files(paths),
                packet=protocol(rows), tasks=public.digest(rows))


def once(name, run, pin, collect):
    path = RUN / (name + ".json")
    if collect:
        if not path.exists():
            print("Collecting", KEY, name, flush=True)
            save(path, dict(identity=pin["identity"], run=run()))
        pin["runs"][name] = digest(path)
    data = json.loads(public_worker.verified(path, pin["runs"][name]))
    if data["identity"] != pin["identity"]:
        raise ValueError("Mismatched replay inputs")
    return data["run"]


def validate(rows, arm, stamp):
    refs.previous.validate(rows, arm, KEY)
    metrics = arm["metrics"]
    if (arm["identity"] != stamp["model"] or any(
            r["route"] != "language" or type(r["generation_tokens"]) is not int
            or type(r["prompt_tokens"]) is not int for r in arm["cases"])
            or metrics["tokens_including_stops"] != sum(r["generation_tokens"] for r in arm["cases"])
            or not all(math.isfinite(metrics[k]) and metrics[k] > 0
                       for k in ("generation_seconds", "peak_mlx_bytes"))):
        raise ValueError("Unmatched raw generation evidence")


def read(collect=False):
    if collect:
        if PIN.exists():
            raise FileExistsError(PIN)
        RUN.mkdir(mode=0o700, exist_ok=True, parents=True)
    tasks, old = prior.repeat.original.packets()
    transfer = prior.transfer.cases()
    rows = old + transfer
    if (len(rows) != 743 or len({r["id"] for r in rows}) != 743
            or protocol(old) != json.loads(prior.repeat.PIN.read_text())["identity"]["packet"]):
        raise ValueError("Unmatched historical replay")
    stamp = identity(rows)
    pin = dict(identity=stamp, runs={}) if collect else json.loads(PIN.read_text())
    if pin["identity"] != stamp:
        raise ValueError("Changed replay packet")
    arm = once("generation", lambda: refs.previous.runner.invoke(worker, rows, KEY), pin, collect)
    validate(rows, arm, stamp)
    groups = {KEY: {}}
    refs.OLD.partition(groups, dict(tasks, transfer=transfer), {KEY: arm}, [KEY])
    raw = once("retention", retention, pin, collect)
    if identity(rows) != stamp or set(pin["runs"]) != {"generation", "retention"}:
        raise ValueError("Changed inputs during replay")
    if collect:
        save(PIN, pin)
    return groups[KEY], raw, arm["metrics"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--collect", action="store_true", help="collect first responses once on MLX")
    actions.add_argument("--grade", action="store_true", help="grade changed code in isolation once")
    args = parser.parse_args()
    if args.collect:
        read(True)
        print("Sealed", digest(PIN))
    else:
        from evals.nano30_replay_grades import assess
        assess(args.grade)


if __name__ == "__main__":
    main()
