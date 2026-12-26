"""Opt-in numerical reader and separate standalone 65M continuation."""
import json
from pathlib import Path

from model.nano.data import BASE
from model.nano11.sources import digest
from model.nano21 import apple
from model.nano27 import reading, runtime as prior
from . import numeric

HERE = Path(__file__).parent
PIN = HERE/"candidate.json"
RUN = BASE/"experiment28"
MODEL = RUN/"fit/language.safetensors"
PARAMS = RUN/"rankers.json"


def identity():
    parent = reading.verify()
    files = {p:digest(HERE/p) for p in (
        "__main__.py","runtime.py","numeric.py","train.py","prepare.py","fit.py",
        "lessons.py","passages.py","fit.json","rankers.json","data.json","review.json")}
    fit = json.loads((HERE/"fit.json").read_text())
    rankers = json.loads((HERE/"rankers.json").read_text())
    if digest(MODEL)!=fit["weights"] or digest(PARAMS)!=rankers["params"]:
        raise ValueError("Changed generator or numerical reader")
    return dict(parent=parent,files=files,weights=fit["weights"],params=rankers["params"])


def verify():
    pin = json.loads(PIN.read_text())
    if pin!=identity():
        raise ValueError("Changed 2.8 preview")
    return pin


class Decoder:
    def __init__(self,parent,params):
        self.parent,self.params = parent,params

    def propose(self,text):
        return numeric.propose(self.params,text)

    apply = staticmethod(numeric.apply)

    def generate(self,mx,tok,ids,limit):
        choice = self.propose(tok.decode(ids[2:-1]))
        return self.apply(tok,self.parent.generate(mx,tok,ids,limit),choice,limit)


def load(raw=False,parent=None):
    pin = verify()
    if raw:
        net = apple.language(MODEL,pin["weights"])
    else:
        if parent is None:
            original = prior.load()
            parent = reading.Decoder(original.parent,original.params)
        net = Decoder(parent,json.loads(PARAMS.read_text()))
    if pin!=verify():
        raise ValueError("Model changed during load")
    return net
