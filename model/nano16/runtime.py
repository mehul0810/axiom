"""Standalone Nano 1.6 package. No tool execution, retrieval or answer repair."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from model.nano.data import BASE
from model.nano11.sources import digest
from model.nano15 import runtime as base
from . import fields,program,relations,story

HERE = Path(__file__).parent
EXPORT = BASE/"1.6"
PIN = HERE/"candidate.json"
AUX = ("rules.json","relations.json","fields.json","fixed.npy","adaptive.npy")


def identity(folder):
    meta = base.verify(folder)
    old = json.loads((base.HERE/"candidate.json").read_text())
    if (meta["sha256"],meta["params"],meta["spec"])!=(old["weights"],old["params"],old["spec"]):
        raise ValueError("Wrong frozen parent")
    files = {name:digest(folder/name) for name in (*AUX,"meta.json","model.safetensors")}
    code = {name:digest(HERE/name) for name in
            ("runtime.py","program.py","relations.py","story.py","fields.py","__main__.py")}
    weights = sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    return dict(weights=weights,files=files,code=code,parent=old["weights"],
                parent_params=old["params"],event_params=story.BUCKETS*len(story.ACTIONS))


def verify(folder=EXPORT):
    pin = json.loads(PIN.read_text())
    if pin["package"]!=identity(folder) or pin["selected"] not in ("fixed","adaptive"):
        raise ValueError("Nano 1.6 package differs from frozen candidate")
    return pin


class Actions:
    def __init__(self,folder,table):
        self.table = list(table)
        self.rules,self.relations,self.fields = [json.loads((folder/name).read_text()) for name in AUX[:3]]
        for index,cell in self.rules["extra"].items():
            if self.table[int(index)][0]!=-1:
                raise ValueError("Cannot replace a learned digit")
            self.table[int(index)] = cell
        self.readers = {mode:np.load(folder/(mode+".npy"),allow_pickle=False) for mode in ("fixed","adaptive")}
        for weights in self.readers.values():
            if weights.shape!=(story.BUCKETS,len(story.ACTIONS)) or not np.isfinite(weights).all():
                raise ValueError("Invalid event reader")

    def propose(self,text,mode):
        if len(text)>4096:
            return None
        record = fields.predict(self.fields,text)
        if record is not None:
            return record
        if any(x.isdecimal() for x in text):
            value = program.predict_program(text,self.rules,self.table)
            if value is not None:
                return value
            return story.predict(self.readers[mode],text,self.table)
        return relations.predict(self.relations,text)


class Decoder:
    def __init__(self,parent,actions,mode):
        self.parent = parent
        self.actions = actions
        self.mode = mode
        self.language = parent.language

    def span(self,text):
        proposed = self.actions.propose(text,self.mode)
        if proposed is not None:
            return proposed
        return self.parent.span(text)


def load(folder=EXPORT, *, adaptive=False):
    pin = verify(folder)
    parent = base.load(folder,base.verify(folder))
    actions = Actions(folder,parent.head.transitions())
    if verify(folder)!=pin:
        raise ValueError("Package changed while loading")
    return Decoder(parent,actions,"adaptive" if adaptive else pin["selected"])
