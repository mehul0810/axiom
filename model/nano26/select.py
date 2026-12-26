"""Select the standalone update exclusively by generalization on development examples."""
import json
from pathlib import Path
import tempfile

from axiom_resources import Planner, model_session
from model.nano11.sources import digest
from model.nano_lab import storage
from . import pilot, prepare, train

PIN = prepare.HERE / "selection.json"
MODEL = prepare.RUN / "selected.safetensors"


def choices():
    return {**{f"diverse-{seed}": train.checkpoint(f"diverse-{seed}") for seed in train.SEEDS},
            "rich": pilot.DEST / "rich.safetensors"}


def winner(trials):
    grid = {(arm, scale) for arm in choices() for scale in train.old.SCALES}
    if len(trials) != len(grid) or {(t["arm"], t["scale"]) for t in trials} != grid:
        raise ValueError("Incomplete development sweep")
    return min(trials, key=lambda t: (train.priority(t["dev"]), t["scale"], t["arm"]))


def checkpoint(row):
    return choices()[row["arm"]] if row["scale"] == 1 else MODEL


def identity():
    return prepare.files([Path(__file__), train.PIN, pilot.PIN, prepare.DATA, pilot.INDEX])


def read():
    record = json.loads(PIN.read_text())
    best = winner(record["trials"])
    if (record["identity"] != identity() or record["best"] != best
            or digest(checkpoint(best)) != record["weights"]):
        raise ValueError("Changed selection or selected weights")
    return record


def sweep(mx, nn, planner, pool, matched, causal, temp):
    from model.nano.model import Decoder
    start = mx.load(str(train.START))
    net = Decoder("fp16")
    net.eval()
    trials = []

    def interpolate(end, scale):
        if end.keys() != start.keys():
            raise ValueError("Mismatched update tensors")
        net.load_weights([(k, a + (end[k]-a)*scale if scale != 1 else end[k])
                          for k, a in start.items()], strict=True)
        mx.eval(net.parameters())

    for arm, path in choices().items():
        end = mx.load(str(path))
        info = causal["arms"][arm] if arm == "rich" else matched["runs"][arm]
        for scale in train.old.SCALES:
            planner.before_load()
            if scale == 1:
                dev = dict(info["dev"])
            else:
                interpolate(end, scale)
                dev = train.evaluate(mx, nn, planner, net, pool, matched["before"])
            dev.pop("correct_guard")
            trials.append(dict(arm=arm, scale=scale, dev=dev))
            print(arm, scale, "pairs", dev["pairs"], "exact", dev["exact"], "lost", dev["losses"], flush=True)
        del end
    best = winner(trials)
    if best["scale"] != 1:
        interpolate(mx.load(str(choices()[best["arm"]])), best["scale"])
        storage.require_space(prepare.RUN, train.START.stat().st_size)
        net.save_weights(str(temp))
    path = temp if best["scale"] != 1 else checkpoint(best)
    return dict(best=best, trials=trials, weights=digest(path))


def main():
    if PIN.exists():
        raise FileExistsError(PIN)
    stamp = identity()
    matched, causal = train.read(), pilot.read()
    pool = prepare.read()
    planner = Planner("eco")
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as folder:
        temp = Path(folder) / MODEL.name
        with model_session("benchmark", planner=planner):
            import mlx.core as mx
            import mlx.nn as nn
            mx.set_default_device(mx.gpu)
            result = sweep(mx, nn, planner, pool, matched, causal, temp)
        if identity() != stamp:
            raise ValueError("Changed candidate set")
        if MODEL.exists():
            if not temp.exists() or digest(MODEL) != result["weights"]:
                raise ValueError("An interrupted selection contains different weights")
        elif temp.exists():
            MODEL.hardlink_to(temp)
        prepare.save(PIN, dict(identity=stamp, **result))
    print("Selected", read()["best"])


if __name__ == "__main__":
    main()
