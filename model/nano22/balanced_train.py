"""Matched continuations of 2.1 in separate write-once experiment directories."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import tempfile
import time

from axiom_resources import Planner, model_session
from evals import nano22b_controls as controls
from evals.nano12_controls import save
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest
from model.nano16.train import fingerprint
from model.nano19 import train as schedule
from model.nano20 import pretrain
from model.nano21 import runtime
from model.nano_lab.encoding import encode_pairs
from . import balance, balanced_data as data, phrases, prepare as pilot, train as original

PIN = pilot.HERE / "balanced_fits.json"
PEAK = original.PEAK
SEED = original.SEED


def identity():
    parent = runtime.verify()
    paths = [Path(__file__), Path(balance.__file__), Path(phrases.__file__),
             Path(data.__file__), data.DATA/"manifest.json", controls.PINS, runtime.PIN]
    old = json.loads(original.PIN.read_text())["identity"]["implementation"]
    if any(digest(pilot.ROOT/f) != sha for f,sha in old.items()) or version("mlx") != "0.33.0":
        raise ValueError("Engine or MLX version changed")
    return dict(parent=parent["weights"], mlx=version("mlx"), seed=SEED, peak=PEAK,
                sources={str(p.relative_to(pilot.ROOT)): digest(p) for p in paths},
                optimizer=old, targets_per_step=balance.QUOTA, steps=balance.STEPS)


def prepare(groups):
    tok = Tokenizer()
    encoded = {kind: list(encode_pairs(tok, ((q,a) for _,q,a in rows))) for kind,rows in groups.items()}
    updates = balance.updates(encoded, SEED)
    if len(updates) != balance.STEPS:
        raise ValueError("Incomplete schedule")
    for spans in updates:
        counts = dict.fromkeys(balance.QUOTA, 0)
        for span in spans:
            counts[span.kind] += span.end - span.start
        if counts != balance.QUOTA or sum(int(mask.sum()) for _, mask in balance.batches(spans)) != balance.LABELS:
            raise ValueError("Invalid update composition")
    return updates


def fit(arm, updates, expected, dictionary):
    planner = Planner("eco")
    with model_session("training", planner=planner), tempfile.TemporaryDirectory(dir=data.RUN) as tmp:
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        from model.nano.engine import Engine
        trainer = Engine()
        trainer.net.load_weights(str(runtime.EXPORT/runtime.WEIGHTS), strict=True)
        before = pretrain.state(mx, trainer.net)
        gradient = balance.gradients(trainer.net)
        start = time.monotonic()
        for step, spans in enumerate(updates, 1):
            if step % 4 == 1:
                planner.before_load()
            lr = schedule.rate(step, balance.STEPS)*PEAK/schedule.PEAK
            loss = balance.step(trainer, gradient, spans, lr)
            if step == 1 or step % 16 == 0:
                print(arm, step, "targets", step*balance.LABELS, "loss", round(loss, 5), flush=True)
        elapsed = time.monotonic()-start
        if trainer.opt.step.item() != balance.STEPS or identity() != expected:
            raise ValueError("Incomplete fit or changed inputs")
        folder = Path(tmp)/arm
        folder.mkdir()
        sha = pretrain.checkpoint(mx, trainer.net, before, folder/runtime.WEIGHTS)
        if dictionary is not None:
            save(folder/"phrases.json", dictionary)
        save(folder/"fit.json", dict(arm=arm, identity=expected, sha256=sha, seconds=elapsed,
                                     updates=balance.STEPS, targets=balance.LABELS*balance.STEPS))
        folder.rename(data.RUN/arm)


def read_arm(arm, expected):
    folder = data.RUN/arm
    result = json.loads((folder/"fit.json").read_text())
    if (result.pop("identity") != expected or result["arm"] != arm
            or result["updates"] != balance.STEPS or result["targets"] != sum(pilot.BUDGET.values())
            or digest(folder/runtime.WEIGHTS) != result["sha256"]):
        raise ValueError("Changed fit")
    if arm == "balanced":
        result["phrases"] = digest(folder/"phrases.json")
    return result


def audit(*, train=False, check=False):
    if train and (PIN.exists() or shutil.disk_usage(data.RUN).free < 3*1024**3):
        raise RuntimeError("Frozen results or insufficient space")
    expected = identity()
    records, meta = data.read()
    controls.read()
    if train or check:
        actual = data.inspect(records)
        if any(meta[key] != value for key,value in actual.items()):
            raise ValueError("Mismatched curriculum or validator")
        schedules = {arm: prepare(records["arms"][arm]) for arm in data.ARMS}
        programs = records["arms"]["balanced"]["program"]
        dictionary = phrases.fit(programs)
        if any(phrases.predict(dictionary,q,a.splitlines()[0]) != a for _,q,a in programs):
            raise ValueError("The fitted grammar conflicts with its training data")
        if check:
            return dict(updates=balance.STEPS, allocation=balance.QUOTA, data=actual,
                        lexicon=len(dictionary["lexicon"]))
    results = {}
    for arm in data.ARMS:
        if train and not (data.RUN/arm).exists():
            fit(arm, schedules[arm], expected, dictionary if arm == "balanced" else None)
        results[arm] = read_arm(arm, expected)
    if (identity() != expected or data.read()[1] != meta
            or len({expected["parent"], *(r["sha256"] for r in results.values())}) != 3):
        raise ValueError("Duplicate checkpoints or changing inputs")
    record = dict(identity=expected, data=meta, arms=results)
    if train:
        saved = json.loads((data.RUN/"balanced"/"phrases.json").read_text())
        if fingerprint(dictionary) != fingerprint(saved):
            raise ValueError("Different phrase data")
        save(PIN, record)
    if record != json.loads(PIN.read_text()):
        raise ValueError("Experiment changed")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--train", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = audit(**vars(args))
    print(json.dumps(result if args.check else result["arms"], indent=2))
