"""Validate every decoder dependency, including the 3.2r support artifact."""
import json
from pathlib import Path
from evals.nano12_controls import save
from model.nano11.sources import digest
from . import prepare,train

MODEL = train.FIT/"model.safetensors"
PIN = prepare.HERE/"candidate.json"


def identity():
    base = train.parent.verify()
    fit = json.loads(train.PIN.read_text())
    if (fit!=json.loads((train.FIT/"record.json").read_text())
            or fit["identity"]!=train.identity()
            or fit["weights"]!=digest(MODEL) or fit["bytes"]!=MODEL.stat().st_size):
        raise ValueError("Changed Nano 3.3 fit or shared dependencies")
    paths = [Path(__file__),train.PIN,train.parent.PIN,prepare.PIN,prepare.HERE/"__main__.py",
             prepare.ROOT/"model/nano/tokenizer.py",prepare.ROOT/"model/nano/__main__.py"]
    shared = train.parent.parent.verify()
    return dict(weights=fit["weights"],parent=base["weights"],support=base["support"],
                counts=fit["verified"]["counts"],checkpoint_bytes=fit["bytes"],
                shared_bytes=shared["checkpoint_bytes"]+shared["shared_bytes"]+base["checkpoint_bytes"],
                files=prepare.files(paths))


def verify():
    record = json.loads(PIN.read_text())
    if record!=identity():
        raise ValueError("Changed Nano 3.3 decoder")
    return record


def load():
    import mlx.core as mx
    from .network import Decoder
    record = verify()
    net = Decoder(train.parent.load())
    net.update.load_weights(str(MODEL),strict=True)
    net.update.eval()
    mx.eval(net.update.parameters())
    if net.counts()!=record["counts"] or verify()!=record:
        raise ValueError("Invalid parameter count or changed checkpoint")
    return net


def seal():
    data = json.loads(prepare.PIN.read_text())["training"]
    fit = json.loads(train.PIN.read_text())
    n = sum(data["counts"].values())
    steps = (n+train.BATCH-1)//train.BATCH
    if (len(fit["curve"])!=train.EPOCHS or any(
            row["epoch"]!=i or row["steps"]!=steps*i or row["targets"]!=data["targets"]*i
            for i,row in enumerate(fit["curve"],1))):
        raise ValueError("Incomplete training budget")
    if not PIN.exists():
        save(PIN,identity())
    print("Nano 3.3",verify()["weights"])


if __name__=="__main__":
    seal()
