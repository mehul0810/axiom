"""One full-network epoch, with frozen Nano 2.6 rehearsal and family-held-out selection."""
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
import time

from axiom_resources import Planner, model_session
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest
from model.nano26 import runtime as prior, train as base
from model.nano_lab import budget, storage
from model.nano_lab.encoding import encode_pairs
from . import prepare

FIT = prepare.RUN / "fit"
PIN = prepare.HERE / "fit.json"
MODEL = FIT / "language.safetensors"
SCHEDULE = dict(batch=32, epochs=1, seed=2701)
RATE = 4e-5


def identity():
    pin = prior.verify()
    paths = [Path(__file__), prepare.PIN, prior.PIN, Path(base.__file__)]
    paths.extend(prepare.HERE.parent / p for p in (
        "nano25/network.py", "nano25/train.py", "nano/model.py", "nano_lab/encoding.py",
        "nano_lab/engine.py", "nano_lab/budget.py", "nano16/language_data.py",
        "nano19/train.py", "nano18/train.py", "nano20/pretrain.py"))
    return dict(parent=pin["weights"], mlx=version("mlx"), files=prepare.old.files(paths),
                schedule=SCHEDULE, peak=RATE, scales=list(base.old.SCALES))


def best(trials):
    if [t["scale"] for t in trials] != list(base.old.SCALES):
        raise ValueError("Incomplete scale grid")
    return min(trials, key=lambda t: base.priority(t["dev"]))


def train(mx, nn, planner, start, pool, report, destination):
    from model.nano25.network import Trainer
    turns = pool["train"] + pool["replay"]
    rows = list(encode_pairs(Tokenizer(), ((q, a) for _, q, a in turns)))
    trainer = Trainer(start, "full", SCHEDULE["seed"])
    before = base.evaluate(mx, nn, planner, trainer.teacher, pool)
    original = base.pretrain.state(mx, trainer.teacher)
    print("Before", before["pairs"], before["exact"], before["guard"], flush=True)
    steps = list(budget.schedule([len(r) for r in rows], **SCHEDULE))
    targets = padded = 0
    mx.reset_peak_memory()
    begin = time.monotonic()
    for step, (_, group) in enumerate(steps, 1):
        if step % 16 == 1:
            planner.before_load()
        x, mask = base.masked([rows[i] for i in group])
        loss = trainer.step(x, mask, [i >= len(pool["train"]) for i in group],
                            base.rate(step, len(steps)) * RATE / base.PEAK)
        targets += int(mask.sum())
        padded += x.size
        if step == 1 or step % 50 == 0:
            print(step, "of", len(steps), "loss", round(loss, 4), "targets", targets, flush=True)
    elapsed = time.monotonic() - begin
    if (trainer.opt.step.item() != len(steps) or len(steps) != report["steps"]
            or targets != report["targets"] or padded != report["padded_positions"]):
        raise ValueError("Training budget mismatch")
    full = base.pretrain.checkpoint(mx, trainer.net, original, destination)
    return before, dict(full=full, seconds=elapsed, parameters=trainer.count, peak=mx.get_peak_memory())


def sweep(mx, nn, planner, start, end, pool, before, output):
    from model.nano.model import Decoder
    left, right = mx.load(str(start)), mx.load(str(end))
    if left.keys() != right.keys():
        raise ValueError("Incompatible updates")
    net = Decoder("fp16")
    net.eval()

    def interpolate(scale):
        net.load_weights([(k, a+(right[k]-a)*scale if scale != 1 else right[k])
                          for k, a in left.items()], strict=True)
        mx.eval(net.parameters())

    trials = []
    for scale in base.old.SCALES:
        planner.before_load()
        interpolate(scale)
        dev = base.evaluate(mx, nn, planner, net, pool, before)
        dev.pop("correct_guard")
        trials.append(dict(scale=scale, dev=dev))
        print(scale, dev["pairs"], dev["exact"], "lost", dev["losses"], flush=True)
    interpolate(best(trials)["scale"])
    net.save_weights(str(output))
    return trials


def read():
    row = json.loads(PIN.read_text())
    if (row != json.loads((FIT / "record.json").read_text()) or row["identity"] != identity()
            or row["best"] != best(row["trials"]) or row["weights"] != digest(MODEL)):
        raise ValueError("Changed training run")
    return row


def main():
    if FIT.exists() or PIN.exists():
        raise FileExistsError(FIT)
    stamp = identity()
    pool, _ = prepare.read()
    report = budget.profile(pool["train"]+pool["replay"], **SCHEDULE)
    start = prior.weights(prior.verify())
    storage.require_space(prepare.RUN, 2*start.stat().st_size)
    planner = Planner("eco")
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as folder:
        stage = Path(folder) / "selected"
        stage.mkdir()
        output, full = stage / MODEL.name, Path(folder) / "full.safetensors"
        with model_session("training", planner=planner):
            import mlx.core as mx
            import mlx.nn as nn
            mx.set_default_device(mx.gpu)
            before, info = train(mx, nn, planner, start, pool, report, full)
            trials = sweep(mx, nn, planner, start, full, pool, before, output)
        before.pop("correct_guard")
        if stamp != identity() or digest(output) == stamp["parent"]:
            raise ValueError("Invalid update or provenance")
        record = dict(identity=stamp, budget=report, run=info, before=before,
                      trials=trials, best=best(trials), weights=digest(output))
        (stage / "record.json").write_text(json.dumps(record))
        stage.rename(FIT)
    prepare.save(PIN, record)
    read()


if __name__ == "__main__":
    main()
