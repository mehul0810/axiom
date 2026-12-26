"""Rebuild the training mixture and pin one complete, opt-in 1.9 checkpoint."""
import json
from pathlib import Path
import shutil
import tempfile

from evals import nano19_worker,public_worker
from evals.nano12_controls import save
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest
from . import prepare,runtime,train


def verify_fit():
    record = json.loads((train.DEST/"meta.json").read_text())
    if record["parent"]!=digest(runtime.prior.PIN) or record["sources"]!=train.sources():
        raise ValueError("Changed training source")
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as tmp:
        if prepare.collect(Path(tmp),Tokenizer())[2]!=record["data"]:
            raise ValueError("Training data or reader weights failed reproduction")
    info = record["training"]
    epochs = info["epochs"]
    if (len(epochs)!=train.EPOCHS or info["parameters"]!=65389057 or info["tensors"]!=80
            or info["selected"]!=min(epochs,key=lambda e:e["dev"]["loss"])["epoch"]):
        raise ValueError("Invalid training record")
    for i,e in enumerate(epochs,1):
        if e["epoch"]!=i or e["sha256"]!=digest(train.DEST/f"epoch-{i}.safetensors"):
            raise ValueError("Unexpected epoch weights")
    return record


def main():
    record = verify_fit()
    info = record["training"]
    selected = info["selected"]
    expected = {runtime.WEIGHTS:info["epochs"][selected-1]["sha256"],**record["data"]["files"]}
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as tmp:
        model = Path(tmp)/"export"
        model.mkdir()
        for name in runtime.FILES:
            source = f"epoch-{selected}.safetensors" if name==runtime.WEIGHTS else name
            shutil.copyfile(train.DEST/source,model/name)
        package = runtime.identity(model)
        if package["files"]!=expected:
            raise ValueError("Staging changed weights")
        pin = dict(package=package,training=record,worker=digest(Path(nano19_worker.__file__)),
                   context=public_worker.CONTEXT,max_tokens=public_worker.CAP,mlx=record["mlx"])
        if runtime.PIN.exists() and pin!=json.loads(runtime.PIN.read_text()):
            raise ValueError("Refusing to replace an existing candidate")
        if runtime.EXPORT.exists():
            if runtime.identity(runtime.EXPORT)!=package:
                raise FileExistsError(runtime.EXPORT)
        else:
            model.rename(runtime.EXPORT)
        if not runtime.PIN.exists():
            save(runtime.PIN,pin)
    print(nano19_worker.checked()["package"]["weights"])


if __name__=="__main__":
    main()
