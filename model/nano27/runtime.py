"""Read-only Nano 2.7 preview. Integrated inference retains the guarded 2.6 model."""
import json
from pathlib import Path

from model.nano.data import BASE
from model.nano11.sources import digest
from model.nano21 import apple
from model.nano26 import guarded
from . import selector

HERE = Path(__file__).parent
PIN = HERE / "candidate.json"
RUN = BASE / "experiment27"
MODEL = RUN / "fit/language.safetensors"
PARAMS = RUN / "selector.json"


def identity():
    parent = guarded.verify()
    files = {p:digest(HERE / p) for p in (
        "__main__.py", "runtime.py", "selector.py", "features.py", "arithmetic.py", "semantics.py",
        "train.py", "prepare.py", "fit.py", "diagnostics.py", "fit.json", "rankers.json",
        "data.json", "review.json")}
    fit = json.loads((HERE / "fit.json").read_text())
    rankers = json.loads((HERE / "rankers.json").read_text())
    if digest(MODEL) != fit["weights"] or digest(PARAMS) != rankers["params"]:
        raise ValueError("Changed generator or selector")
    return dict(parent=parent, files=files, weights=fit["weights"], params=rankers["params"])


def verify():
    pin = json.loads(PIN.read_text())
    if pin != identity():
        raise ValueError("Changed 2.7 preview")
    return pin


class Decoder:
    def __init__(self, parent, params, strict=False):
        self.parent, self.params, self.strict = parent, params, strict

    def propose(self, text):
        return selector.propose(self.params, text)

    apply = staticmethod(selector.apply)

    def generate(self, mx, tok, ids, limit):
        proposal = self.propose(tok.decode(ids[2:-1]))
        before = self.parent.generate(mx, tok, ids, limit)
        return self.apply(tok, before, proposal, limit, strict=self.strict)


def load(raw=False, parent=None, *, strict=False):
    pin = verify()
    if raw:
        net = apple.language(MODEL, pin["weights"])
    else:
        net = Decoder(parent if parent is not None else guarded.load(),
                      json.loads(PARAMS.read_text()),strict)
    if pin != verify():
        raise ValueError("Model changed during load")
    return net
