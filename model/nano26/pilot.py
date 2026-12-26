"""Causal continuation at equal targets and steps using screened, whole records."""
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import tempfile
import time

import numpy as np

from axiom_resources import Planner, model_session
from model.nano.tokenizer import BOS, EOS, Tokenizer
from model.nano11 import prepare as packing, train as weights
from model.nano11.sources import digest
from model.nano18.train import validation
from model.nano19.train import PEAK, rate
from model.nano20 import corpus, pretrain
from model.nano21 import prepare as prior
from model.nano_lab import storage
from model.nano_lab.cache import NanoCache
from . import prepare, train, pilot_data as source

INDEX = prepare.HERE / "pilot_inputs.json"
DEST = prepare.RUN / "pilot"
PIN = prepare.HERE / "pilot.json"
WIDTH = 256
BATCH = 16
PEAK_RATE = .000025
CHUNK = 4 * 1024**2
SEED = 26003


def pack(rows, target):
    rng = Random(SEED)
    items = [r for _, r in rows]
    if any(len(r) < 3 or len(r) > WIDTH+1 or r[0] != BOS or r[-1] != EOS
           or r.dtype != np.uint16 or np.any(r[1:] == BOS) or r.max() >= 16384 for r in items):
        raise ValueError("Expected complete valid examples")
    rng.shuffle(items)
    data = packing.packed(items, WIDTH)
    order = list(range(len(data)))
    rng.shuffle(order)
    if np.count_nonzero(data != BOS) != target:
        raise ValueError("Packed target count changed")
    return data[order]


def batches(data, steps):
    if not steps <= len(data) <= steps * BATCH:
        raise ValueError("Incompatible step budget")
    for i in range(steps):
        part = data[len(data)*i//steps:len(data)*(i+1)//steps]
        if len(part) != BATCH:
            part = np.pad(part, ((0, BATCH-len(part)), (0, 0)), constant_values=BOS)
        yield part


def identity():
    modules = (source, packing, weights, corpus, prior, prior.quality, source.balanced,
               source.old, source.replay, source.curated.reserve)
    return dict(parent=train.environment(), files=prepare.files(
        [Path(__file__), prepare.HERE.parent / "nano/engine.py", *[Path(m.__file__) for m in modules]]))


def build():
    cache = NanoCache(prepare.BASE.parent)
    before = identity()
    storage.require_space(prepare.RUN, 256 * 1024**2)
    pool, meta = source.build(prepare.protected())
    mapping = {}
    blocks = {}
    for name, rows in pool.items():
        data = pack(rows, source.BUDGET)
        blob = data.astype("<u2", copy=False).tobytes()
        key = sha256(blob).hexdigest()
        items = {f"packed-{key}-{i}": blob[j:j+CHUNK] for i, j in enumerate(range(0, len(blob), CHUNK))}
        mapping[name] = dict(windows=len(data), sha256=key, keys=list(items))
        blocks.update(items)
        print(name, len(rows), "examples", len(data), "windows", flush=True)
    if before != identity():
        raise ValueError("Pilot sources changed")
    record = dict(identity=before, data=meta, arrays=mapping, seed=SEED, width=WIDTH, batch=BATCH,
                  steps=max((s["windows"]+BATCH-1)//BATCH for s in mapping.values()))
    record = json.loads(json.dumps(record, allow_nan=False))
    if INDEX.exists() and record != json.loads(INDEX.read_text()):
        raise ValueError("Cannot replace frozen inputs")
    cache.store("2.6", blocks)
    if not INDEX.exists():
        prepare.save(INDEX, record)
    return record


def inputs():
    spec = json.loads(INDEX.read_text())
    if spec["identity"] != identity() or set(spec["arrays"]) != {"control","rich"}:
        raise ValueError("Unexpected pilot sources or arms")
    arrays = {}
    cache = NanoCache(prepare.BASE.parent)
    for name, entry in spec["arrays"].items():
        parts = [cache.get("2.6", k) for k in entry["keys"]]
        if None in parts:
            raise ValueError("Missing derived blocks. Run pilot prepare with original training records.")
        raw = b"".join(parts)
        if sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError("Invalid training array")
        data = np.frombuffer(raw, dtype="<u2").reshape(entry["windows"], WIDTH+1)
        if (np.count_nonzero(data != BOS) != source.BUDGET or data.max() >= 16384
                or spec["data"]["arms"][name]["targets"] != source.BUDGET):
            raise ValueError("Wrong input distribution")
        arrays[name] = data
    return spec, arrays


def diagnostics(mx, nn, net, prose, code):
    result = dict(prose=pretrain.measure(mx, net, prose), code=validation(mx, nn, net, code, Tokenizer()))
    if not math.isfinite(result["code"]["loss"]):
        raise ValueError("Non-finite development loss")
    return result


def fit(mx, nn, planner, name, data, steps, folder, dev, pool, baseline):
    from model.nano.engine import Engine
    engine = Engine()
    engine.net.load_weights(str(train.START), strict=True)
    before = pretrain.state(mx, engine.net)
    marks = [source.BUDGET // 10, source.BUDGET // 2, source.BUDGET]
    mx.reset_peak_memory()
    reports = []
    active = targets = 0
    for step, x in enumerate(batches(data, steps), 1):
        if step % 16 == 1:
            planner.before_load()
        mask = weights.weights(x, prompt=.5)
        lr = PEAK_RATE * rate(step, steps)/PEAK
        start = time.monotonic()
        loss = engine.step(x, mask, lr)
        active += time.monotonic()-start
        targets += int(np.count_nonzero(mask))
        if step == 1 or step % 100 == 0:
            print(name, step, "of", steps, "loss", round(loss,4), "targets", targets,
                  "active seconds", round(active,1), flush=True)
        if marks and targets >= marks[0]:
            marks.pop(0)
            result = diagnostics(mx, nn, engine.net, *dev)
            reports.append(dict(step=step, targets=targets, **result))
            print(name, targets, "prose", result["prose"]["loss"], "code", result["code"]["loss"], flush=True)
    if marks or targets != source.BUDGET or engine.opt.step.item() != steps:
        raise ValueError("Incomplete pilot")
    storage.require_space(prepare.RUN, train.START.stat().st_size)
    sha = pretrain.checkpoint(mx, engine.net, before, folder / (name + ".safetensors"))
    return dict(sha256=sha, targets=targets, steps=steps, seconds=active, development=reports,
                peak_bytes=mx.get_peak_memory(), dev=train.evaluate(mx, nn, planner, engine.net, pool, baseline))


def read():
    record = json.loads(PIN.read_text())
    if (record["identity"] != identity() or digest(INDEX) != record["index"]
            or record != json.loads((DEST / "record.json").read_text())
            or set(record["arms"]) != {"rich", "control"}):
        raise ValueError("Invalid pilot record")
    for name, arm in record["arms"].items():
        if (arm["targets"] != source.BUDGET or arm["steps"] != record["steps"]
                or arm["sha256"] != digest(DEST / (name + ".safetensors"))):
            raise ValueError("Pilot weights or budget changed")
    return record


def run():
    if PIN.exists() or DEST.exists():
        raise FileExistsError(DEST)
    baseline = train.read()["before"]
    pool = prepare.read()
    storage.require_space(prepare.RUN, 2 * train.START.stat().st_size)
    spec, arrays = inputs()
    planner = Planner("eco")
    code = [r for r in prior.read()[0]["dev"] if r[0] == "program"]
    if len(code) != 128:
        raise ValueError("Changed development programs")
    dev = corpus.load()[1], code
    record = dict(identity=spec["identity"], index=digest(INDEX), peak=PEAK_RATE,
                  steps=spec["steps"], arms={})
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as tmp:
        folder = Path(tmp)
        with model_session("training", planner=planner):
            import mlx.core as mx
            import mlx.nn as nn
            from model.nano21 import apple
            mx.set_default_device(mx.gpu)
            parent = apple.language(train.START, spec["identity"]["parent"]["parent"], compact=False)
            record["before"] = diagnostics(mx, nn, parent, *dev)
            del parent
            for name, data in arrays.items():
                record["arms"][name] = fit(mx, nn, planner, name, data, spec["steps"], folder, dev, pool, baseline)
        if record["identity"] != identity() or record["index"] != digest(INDEX):
            raise ValueError("Pilot inputs changed")
        (folder / "record.json").write_text(json.dumps(record, indent=2))
        folder.rename(DEST)
    prepare.save(PIN, record)
    read()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "fit"))
    if parser.parse_args().action == "prepare":
        build()
        inputs()
    else:
        run()
