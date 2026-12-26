"""Reproduce the checked mixture and install the lowest development loss epoch once."""
import json
from pathlib import Path
import shutil
import tempfile

from evals import nano18_worker,public_worker
from evals.nano12_controls import save
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest
from model.nano_lab.engine import EXPORT,PARENT_SHA
from . import prepare,runtime,train


def check(folder):
    record = json.loads((folder/"meta.json").read_text())
    if (record["sources"]!=train.sources() or record["parent"]!=PARENT_SHA
            or digest(EXPORT/"model.safetensors")!=PARENT_SHA):
        raise ValueError("Changed training inputs")
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as tmp:
        if prepare.collect(Path(tmp),Tokenizer())[2]!=record["data"]:
            raise ValueError("Training inputs or fitted readers did not reproduce")
    info = record["training"]
    epochs = info["epochs"]
    winner = min(epochs,key=lambda e:e["dev"]["loss"])
    if (len(epochs)!=train.EPOCHS or winner["epoch"]!=info["selected"]
            or winner["dev"]["loss"]>=info["initial"]["loss"]):
        raise ValueError("Invalid epoch selection")
    for i,e in enumerate(epochs,1):
        if e["epoch"]!=i or digest(folder/f"epoch{i}.safetensors")!=e["sha256"]:
            raise ValueError("Changed transformer weights")
    for name,sha in record["data"]["files"].items():
        if digest(folder/name)!=sha:
            raise ValueError("Changed reader")
    return record


def export():
    record = check(train.DEST)
    epoch = record["training"]["selected"]
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as tmp:
        folder = Path(tmp)/"candidate"
        folder.mkdir()
        for k in runtime.READERS:
            shutil.copyfile(train.DEST/(k+".json"),folder/(k+".json"))
        shutil.copyfile(train.DEST/f"epoch{epoch}.safetensors",folder/runtime.HEAD)
        expected = {**record["data"]["files"],
                    runtime.HEAD:record["training"]["epochs"][epoch-1]["sha256"]}
        if {p.name:digest(p) for p in folder.iterdir()}!=expected:
            raise ValueError("Staged weights differ from fitted weights")
        pin = dict(package=runtime.identity(folder),training=record,
                   worker=digest(Path(nano18_worker.__file__)),mlx=record["mlx"],
                   context=public_worker.CONTEXT,max_tokens=public_worker.CAP)
        if runtime.PIN.exists() and json.loads(runtime.PIN.read_text())!=pin:
            raise ValueError("Local trial differs from frozen candidate")
        if runtime.EXPORT.exists():
            if runtime.identity(runtime.EXPORT)!=pin["package"]:
                raise FileExistsError(runtime.EXPORT)
        else:
            folder.rename(runtime.EXPORT)
        if not runtime.PIN.exists():
            save(runtime.PIN,pin)
    print(nano18_worker.checked()["package"]["weights"])


if __name__=="__main__":
    export()
