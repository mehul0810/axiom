"""Verify the shared weights and the one incremental 3.2 checkpoint before inference."""
import json
from pathlib import Path
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano31 import runtime as parent
from . import prepare, train

MODEL = train.FIT/"model.safetensors"
PIN = prepare.HERE/"candidate.json"


def identity():
    base = parent.verify()
    fit = json.loads(train.PIN.read_text())
    if (fit!=json.loads((train.FIT/"record.json").read_text())
            or fit["identity"]["parent"]!=base["weights"] or fit["identity"]["trunk"]!=base["parent"]
            or digest(MODEL)!=fit["weights"] or MODEL.stat().st_size!=fit["bytes"]):
        raise ValueError("Inconsistent Nano 3.2 weights or shared files")
    paths = [Path(__file__), train.PIN, parent.PIN, prepare.PIN, prepare.HERE/"network.py",
             prepare.HERE/"__main__.py", prepare.ROOT/"model/nano31/network.py",
             prepare.ROOT/"model/nano31/runtime.py", prepare.ROOT/"model/nano/tokenizer.py"]
    return dict(weights=fit["weights"],parent=base["weights"],trunk=base["parent"],
                counts=fit["verified"]["counts"], checkpoint_bytes=fit["bytes"],
                shared_bytes=base["checkpoint_bytes"]+base["shared_bytes"], files=prepare.files(paths))


def verify():
    record = json.loads(PIN.read_text())
    if record!=identity():
        raise ValueError("Changed Nano 3.2 runtime, weights or dependencies")
    return record


def load():
    import mlx.core as mx
    from .network import Decoder
    record = verify()
    net = Decoder(parent.load(),json.loads(train.PIN.read_text())["symbols"])
    net.update.load_weights(str(MODEL),strict=True)
    net.update.eval()
    mx.eval(net.update.parameters())
    if net.counts()!=record["counts"] or verify()!=record:
        raise ValueError("Invalid decoder or changed checkpoint")
    return net


def seal():
    record = json.loads(train.PIN.read_text())
    if (record["identity"]!=train.identity() or len(record["curve"])!=train.EPOCHS
            or record["curve"][-1]["steps"]!=train.EPOCHS*sum(
                json.loads(prepare.PIN.read_text())["groups"].values())//train.BATCH):
        raise ValueError("Incomplete or unverified fit")
    if not PIN.exists():
        save(PIN,identity())
    print("Nano 3.2",verify()["weights"])


if __name__=="__main__":
    seal()
