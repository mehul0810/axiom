"""Validate both stages, the installed parent and every file before installation."""
import json
import math
from pathlib import Path
import shutil
import tempfile

from evals import nano20_worker,public_worker
from evals.nano12_controls import save
from model.nano11.sources import digest
from . import corpus,prepare,pretrain,runtime,train


def selection(fit):
    epochs = fit["epochs"]
    if len(epochs)!=train.EPOCHS:
        raise ValueError("Missing an epoch")
    for metrics in [fit["initial"],*(e["dev"] for e in epochs)]:
        score = train.objective(metrics)
        if not math.isfinite(score) or metrics["loss"]!=score:
            raise ValueError("Invalid development measurements")
    for i,e in enumerate(epochs,1):
        if e["epoch"]!=i:
            raise ValueError("Changed development criterion")
    best = min(epochs,key=lambda e:e["dev"]["loss"])
    if best["epoch"]!=fit["selected"] or best["dev"]["loss"]>=fit["initial"]["loss"]:
        raise ValueError("Invalid or unsuccessful instruction fit")
    return best


def checked():
    record = json.loads((train.DEST/"meta.json").read_text())
    prose,_,spec = corpus.load()
    turns,_,lessons = prepare.load()
    if (train.language_record(spec)!=record["prose"] or lessons!=record["lessons"]
            or record["code"]!=digest(Path(train.__file__))):
        raise ValueError("Training data or sources changed")
    fit = record["fit"]
    selected = selection(fit)
    total = steps = 0
    for e in fit["epochs"]:
        i = e["epoch"]
        if e["sha256"]!=digest(train.DEST/f"epoch-{i}.safetensors"):
            raise ValueError("Unexpected epoch weights")
        for make,group in train.blocks(turns,prose,i):
            total+=int(make(group)[1].sum())
            steps+=1
    if steps!=fit["steps"] or total!=fit["targets"]:
        raise ValueError("Incomplete schedule")
    return record,selected


def main():
    record,selected = checked()
    weights = train.DEST/("epoch-"+str(selected["epoch"])+".safetensors")
    with tempfile.TemporaryDirectory(dir=corpus.RUN) as tmp:
        folder = Path(tmp)/"package"
        folder.mkdir()
        shutil.copyfile(weights,folder/runtime.WEIGHTS)
        shutil.copyfile(prepare.DATA/"programs.json",folder/"programs.json")
        package = runtime.identity(folder)
        if package["files"]!={runtime.WEIGHTS:selected["sha256"],
                             "programs.json":record["lessons"]["files"]["programs.json"]}:
            raise ValueError("Export changed the model")
        pin = dict(training=record,package=package,worker=digest(Path(nano20_worker.__file__)),
                   context=public_worker.CONTEXT,max_tokens=public_worker.CAP,mlx=record["prose"]["mlx"])
        if runtime.PIN.exists() and json.loads(runtime.PIN.read_text())!=pin:
            raise ValueError("Refusing to change a frozen candidate")
        if runtime.EXPORT.exists():
            if runtime.identity(runtime.EXPORT)!=package:
                raise FileExistsError(runtime.EXPORT)
        else:
            folder.rename(runtime.EXPORT)
        if not runtime.PIN.exists():
            save(runtime.PIN,pin)
    print(nano20_worker.checked()["package"]["weights"])


if __name__=="__main__":
    main()
