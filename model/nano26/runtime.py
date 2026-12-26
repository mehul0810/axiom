"""Explicit research preview with two independent inference paths."""
import json
from pathlib import Path

from model.nano.data import BASE
from model.nano11.sources import digest
from model.nano21 import apple
from model.nano25 import runtime as prior
from . import selector

HERE = Path(__file__).parent
RUN = BASE / "experiment26"
PIN = HERE / "candidate.json"
PARAMS = RUN / "selector.json"


def weights(pin):
    relative = Path(pin["checkpoint"])
    if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".safetensors":
        raise ValueError("Invalid checkpoint location")
    path = RUN / relative
    if not path.resolve().is_relative_to(RUN.resolve()):
        raise ValueError("Checkpoint outside experiment")
    return path


def identity(relative):
    prior.verify()
    files = {name: digest(HERE / name) for name in (
        "__main__.py", "runtime.py", "selector.py", "fit_reader.py", "select.py",
        "matched.json", "pilot.json", "pilot_inputs.json", "selection.json", "reader_fit.json")}
    model = json.loads((HERE / "selection.json").read_text())
    reader = json.loads((HERE / "reader_fit.json").read_text())
    if (digest(PARAMS) != reader["params"] or
            digest(weights(dict(checkpoint=relative))) != model["weights"]):
        raise ValueError("Changed 2.6 model or reader")
    return dict(checkpoint=relative, weights=model["weights"], reader=reader["params"],
                parent=digest(prior.PIN), files=files)


def verify():
    pin = json.loads(PIN.read_text())
    if pin != identity(pin["checkpoint"]):
        raise ValueError("Unexpected 2.6 model or inference source")
    return pin


class Decoder:
    def __init__(self, parent, params):
        self.parent, self.params = parent, params

    def propose(self, text):
        return selector.propose(self.params, selector.scores(text))

    apply = staticmethod(selector.apply)

    def generate(self, mx, tok, ids, limit):
        proposal = self.propose(tok.decode(ids[2:-1]))
        prior_answer = self.parent.generate(mx, tok, ids, limit)
        return self.apply(tok, prior_answer, proposal, limit)


def load(raw=False, parent=None):
    pin = verify()
    if raw:
        model = apple.language(weights(pin), pin["weights"])
    else:
        model = Decoder(parent if parent is not None else prior.load(), json.loads(PARAMS.read_text()))
    if verify() != pin:
        raise ValueError("Model changed during load")
    return model


if __name__ == "__main__":
    from . import prepare, select, fit_reader, pilot, train
    from model.nano_lab import storage
    train.read()
    pilot.read()
    record = select.read()
    if json.loads(fit_reader.PIN.read_text())["identity"] != fit_reader.identity():
        raise ValueError("Changed reader calibration")
    selected = select.checkpoint(record["best"])
    stamp = identity(str(selected.relative_to(RUN)))
    paths = [selected, train.START, prior.WEIGHTS, *select.choices().values(),
             *(train.checkpoint(f"control-{s}") for s in train.SEEDS),
             pilot.DEST / "control.safetensors"]
    storage.reference(pilot.NanoCache(BASE.parent), "2.6", storage.inventory(),
                      [str(p.relative_to(BASE)) for p in paths])
    if not PIN.exists():
        prepare.save(PIN, stamp)
    print("Verified", verify()["weights"])
