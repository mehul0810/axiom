"""Recheck the failed Metal precision probe on a fixed CPU stream. Keep both records."""
import json
from pathlib import Path

from evals import nano36_prose as probe
from evals.nano36_prose import (BASE, KEY, Planner, files, history, model_session, parent,
                                public, public_worker, runtime, save)

REPORT = Path(__file__).with_suffix(".json")


def run():
    data = history.shared.prepare
    source = json.loads(probe.REPORT.read_text())
    paths = [Path(__file__), probe.REPORT, *(data.ROOT/p for p in source["files"])]
    stamp = files(paths)
    if (str(Path(probe.__file__).relative_to(data.ROOT)) not in stamp or
            any(stamp[p] != sha for p,sha in source["files"].items())):
        raise ValueError("Changed original inputs")
    pin = json.loads(history.PIN.read_text())
    original = json.loads(public_worker.verified(history.RUN/"retention.json",pin["runs"]["retention"]))
    texts = data.prior.encode_prose(data.read()["text_test"],history.worker.nano.Tokenizer())
    sizes = [len(row)-1 for row in texts]
    if (original["identity"] != pin["identity"] or sizes != original["run"]["lengths"]
            or len(sizes) != 331 or sum(sizes) != 36217):
        raise ValueError("Different prose packet")

    trials = []
    planner = Planner("eco")
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        import mlx.nn as nn
        mx.set_default_device(mx.cpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        for name, loader in ((BASE,parent), (KEY,runtime), (KEY,runtime)):
            net = loader.load()
            if mx.default_device() != mx.cpu:
                raise ValueError("Expected CPU reference")
            result, legacy = probe.measure(mx,nn,net,texts,planner)
            del net
            trials.append(dict(model=name,host=result,mlx_digest=public.digest(legacy)))
            print(name,result,flush=True)

    if files(paths) != stamp:
        raise ValueError("Changed inputs")
    record = dict(files=stamp,device="cpu",runs=trials,matched=trials[1]==trials[2],
                  unchanged=trials[0]["host"]==trials[1]["host"])
    if not REPORT.exists():
        save(REPORT,record)
    if record != json.loads(REPORT.read_text()) or not record["matched"]:
        raise ValueError("CPU replay differed")


if __name__ == "__main__":
    run()
