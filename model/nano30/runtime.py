"""Load the independent, development-selected decoder using two checked weight files."""
import json
from pathlib import Path

from model.nano.data import BASE, ROOT
from model.nano11.sources import digest
from model.nano21 import apple

HERE = Path(__file__).parent
PIN, FIT = HERE/"candidate.json", HERE/"fit.json"
TRUNK = BASE/"experiment28/fit/language.safetensors"
MODEL = BASE/"experiment30/fit/model.safetensors"


def identity():
    record = json.loads(FIT.read_text())
    if record != json.loads((MODEL.parent/"record.json").read_text()):
        raise ValueError("Local fit differs from the selected run")
    selected = record["selected"]
    if selected not in ("last_two", "frozen"):
        raise ValueError("Unknown training arm")
    arm = record["arms"][selected]
    parent, weights = digest(TRUNK), digest(MODEL)
    if (parent != record["identity"]["parent"] or weights != arm["weights"]
            or arm["bytes"] != MODEL.stat().st_size):
        raise ValueError("Nano 3.0 checkpoint mismatch")
    files = [HERE/f for f in ("fit.json", "runtime.py", "network.py", "__main__.py", "data.json")]
    files.extend(ROOT/f for f in ("model/nano/model.py", "model/nano/config.json", "model/nano/tokenizer.py",
                                  "model/nano/vocab.json", "model/nano/__main__.py", "model/nano21/apple.py"))
    return dict(selected=selected, parent=parent, weights=weights, counts=arm["counts"],
                checkpoint_bytes=arm["bytes"], shared_bytes=TRUNK.stat().st_size,
                files={str(p.relative_to(ROOT)):digest(p) for p in files})


def verify():
    record = json.loads(PIN.read_text())
    if record != identity():
        raise ValueError("Changed Nano 3.0 runtime or weights")
    return record


def load():
    import mlx.core as mx
    from .network import Decoder
    pin = verify()
    net = Decoder(apple.language(TRUNK, pin["parent"]), pin["selected"] == "last_two")
    net.payload().load_weights(str(MODEL), strict=True)
    net.tail.eval()
    mx.eval(net.tail.parameters())
    if net.counts() != pin["counts"] or verify() != pin:
        raise ValueError("Invalid shape or changed model")
    return net


def seal():
    from evals.nano12_controls import save
    from . import train
    fit = json.loads(FIT.read_text())
    if (fit["identity"] != train.identity() or fit["selected"] != train.select(fit["arms"])
            or fit["learned"] != train.qualifies(fit["arms"][fit["selected"]])):
        raise ValueError("Unverified development selection")
    if not PIN.exists():
        save(PIN, identity())
    print(verify())


if __name__ == "__main__":
    seal()
