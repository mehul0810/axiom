"""Load the pinned shared encoder and calibrated comparison, with the original parent intact."""
import json
import math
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
            or fit["identity"]!=train.identity() or fit["weights"]!=digest(MODEL)
            or fit["bytes"]!=MODEL.stat().st_size):
        raise ValueError("Changed Nano 3.4 fit or shared dependencies")
    data = json.loads(prepare.PIN.read_text())
    n = sum(data["train"]["counts"].values())
    steps = (n+train.BATCH-1)//train.BATCH
    curve = fit["curve"]
    spans = sum(data["train"]["counts"][k] for k in ("direct","join","passages","authored","quote"))
    pref = fit["preference"]
    if (len(curve)!=train.EPOCHS or any(row["epoch"]!=i or row["steps"]!=steps*i or
            row["spans"]!=spans*i or row["tokens"]!=curve[0]["tokens"]*i or row["tokens"]<=0
            or not math.isfinite(row["loss"]) for i,row in enumerate(curve,1))
            or len(pref["coefficients"])!=5 or not all(map(math.isfinite,pref["coefficients"]))
            or pref["examples"]!=sum(data["calibration"]["counts"].values())
            or not 0<pref["reader_wins"]<pref["examples"] or not 0<pref["parent_wins"]<pref["examples"]
            or pref["reader_wins"]+pref["parent_wins"]>pref["examples"]):
        raise ValueError("Incomplete training or calibration")
    paths = [Path(__file__),train.PIN,train.parent.PIN,prepare.PIN,prepare.HERE/"__main__.py",
             prepare.ROOT/"model/nano/tokenizer.py",prepare.ROOT/"model/nano/__main__.py"]
    return dict(weights=fit["weights"],parent=base["weights"],symbols=fit["symbols"],
                coefficients=pref["coefficients"],counts=fit["verified"]["counts"],
                checkpoint_bytes=fit["bytes"],shared_bytes=base["checkpoint_bytes"]+base["shared_bytes"],
                files=prepare.files(paths))


def verify():
    record = json.loads(PIN.read_text())
    if record!=identity():
        raise ValueError("Changed Nano 3.4 decoder")
    return record


def load():
    import mlx.core as mx
    from .network import Decoder
    record = verify()
    net = Decoder(train.parent.load(),record["symbols"],record["coefficients"])
    net.update.load_weights(str(MODEL),strict=True)
    net.update.eval()
    mx.eval(net.update.parameters())
    if net.counts()!=record["counts"] or verify()!=record:
        raise ValueError("Invalid parameter count or changed checkpoint")
    return net


if __name__=="__main__":
    if not PIN.exists():
        save(PIN,identity())
    print("Nano 3.4",verify()["weights"])
