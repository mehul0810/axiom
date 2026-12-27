"""Fit an alternative small residual using only the admitted training examples."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano33 import runtime as parent
from model.nano.tokenizer import Tokenizer
from . import evidence,prepare

PLAN = prepare.HERE/"RECOVERY.md"
PIN = prepare.HERE/"refit.json"
FIT = prepare.RUN/"refit"
MODEL = FIT/"residual.npz"


def inputs():
    base = parent.verify()
    paths = [Path(__file__),Path(evidence.__file__),PLAN,prepare.PIN,parent.PIN,Path(prepare.__file__)]
    return dict(files=prepare.files(paths),parent=base["weights"],numpy=np.__version__)


def fit(reproduce=False):
    if not reproduce and (FIT.exists() or PIN.exists()):
        raise FileExistsError("Recovery fit exists")
    stamp = inputs()
    rows = [r for group in prepare.load() for r in group]
    print("Verified",len(rows),"admitted training records",flush=True)
    start = perf_counter()
    meta,w = evidence.train_text(rows,Tokenizer())
    print("Text dimensions",[(k,a.shape) for k,a in w.items()],flush=True)
    meta["idf"] = evidence.frequencies(rows)
    weights,attention = evidence.learn_attention(rows,meta["idf"])
    w.update(weights)
    if not all(np.isfinite(a).all() for a in w.values()):
        raise ValueError("Non-finite model")
    parameters = sum(a.size for a in w.values())
    # Serialize vocabularies with the fitted tensors. Never load pickled Python objects.
    w["metadata"] = np.frombuffer(json.dumps(meta,sort_keys=True).encode(),np.uint8)
    with TemporaryDirectory(dir=prepare.RUN) as tmp:
        stage = Path(tmp)/"refit"
        stage.mkdir()
        path = stage/MODEL.name
        np.savez(path,**w)
        data = dict(inputs=stamp,weights=digest(path),parameters=parameters,attention=attention,
                    seconds=perf_counter()-start,bytes=path.stat().st_size)
        if inputs()!=stamp:
            raise ValueError("Changed recovery data during fit")
        if reproduce:
            original = json.loads(PIN.read_text())
            if any(original[k]!=v for k,v in data.items() if k!="seconds"):
                raise ValueError("Different recovery fit")
            print("Reproduced",data["weights"])
            return
        save(stage/"record.json",data)
        stage.rename(FIT)
        save(PIN,data)
        print("Frozen",data["weights"],attention)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduce",action="store_true")
    fit(**vars(parser.parse_args()))
