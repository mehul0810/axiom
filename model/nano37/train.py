"""Deterministic training with independent reruns and immutable final weights."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from axiom_resources import Planner, model_session
from evals import nano36_gradients
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano31 import train as optimizer
from model.nano31 import runtime as parent
from model.nano_lab import budget, storage, replicate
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
             Path(replicate.__file__), prepare.ROOT/"model/nano36/embedding.py",
             prepare.ROOT/"model/nano36/network.py", prepare.HERE/"network.py", prepare.ROOT/"model/nano32/network.py",
             nano36_gradients.PIN]
    return dict(files=prepare.files(paths), parent=parent.verify()["weights"], seed=prepare.SEED,
                batch=BATCH, epochs=EPOCHS, peak=RATE, mlx=version("mlx"), numpy=np.__version__)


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
            from .network import Encoder
            plan = replicate.Schedule(Encoder,features,BATCH,EPOCHS,RATE,SEEDS,STEPS,MODEL,SPEC)
            result = replicate.run(plan,mx,planner,rows,spec,folder)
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
