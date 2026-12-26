"""Versioned evidence readers. Never overwrite an earlier structured decision."""
from hashlib import sha256
import json
import math

from model.nano11.sources import digest
from model.nano16 import runtime as parent
from . import events, polar, semantic
from .prepare import HERE

EXPORT = parent.EXPORT.with_name("1.7")
PIN = HERE/"candidate.json"
AUX = ("fixed.json","adaptive.json","semantic.json")
MODES = ("fixed","adaptive")


def identity(folder):
    prior = parent.verify(folder)
    files = {**prior["package"]["files"],**{k:digest(folder/k) for k in AUX}}
    code = {k:digest(HERE/k) for k in
            ("__init__.py","__main__.py","prepare.py","runtime.py","semantic.py","events.py","polar.py")}
    weights = sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    return dict(files=files,code=code,weights=weights,parent=digest(parent.PIN))


def verify(folder=EXPORT):
    pin = json.loads(PIN.read_text())
    if (pin["package"]!=identity(folder) or pin["selected"] not in MODES
            or pin["selected"]!=pin["events"]["selected"]):
        raise ValueError("Nano 1.7 package differs from frozen candidate")
    return pin


class Actions:
    def __init__(self,folder,previous):
        self.previous = previous
        self.reader = json.loads((folder/"semantic.json").read_text())
        self.weights = {k:json.loads((folder/(k+".json")).read_text()) for k in MODES}
        for weights in (*self.weights.values(),self.reader["rank"]):
            if not weights or not all(math.isfinite(x) for x in weights.values()):
                raise ValueError("Invalid reader weights")

    def propose(self,text,mode):
        if len(text)>3072 or text.count("?")!=1:
            return None
        if any(c.isdecimal() for c in text):
            value = events.predict(self.weights[mode],text,self.previous.actions.table)
        else:
            value = polar.predict(self.previous.actions.relations["edge"],text)
            if value is None:
                value = semantic.predict(self.reader,text)
        if value is None or self.previous.span(text) is not None:
            return None
        return value


def load(folder=EXPORT,*,mode=None):
    pin = verify(folder)
    if mode is not None and mode not in MODES:
        raise ValueError("Unknown practice policy")
    previous = parent.load(folder)
    actions = Actions(folder,previous)
    if verify(folder)!=pin:
        raise ValueError("Package changed while loading")
    return parent.Decoder(previous,actions,mode or pin["selected"])
