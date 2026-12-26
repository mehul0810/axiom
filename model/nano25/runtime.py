"""Two opt-in paths. Keep the unassisted update isolated from the retained model."""
import json
from pathlib import Path

from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano21 import apple
from model.nano23.runtime import completion
from model.nano24 import preserved
from . import reader

HERE = Path(__file__).parent
FIT = nano.BASE/"experiment25"/"fit"
PARAMS = FIT.parent/"reader.json"
PIN = HERE/"candidate.json"
WEIGHTS = FIT/"model.safetensors"


def identity():
    preserved.verify()
    paths = [HERE/name for name in ("__main__.py","runtime.py","reader.py","fits.json","reader_fit.json")]
    fits = json.loads((HERE/"fits.json").read_text())
    ranker = json.loads((HERE/"reader_fit.json").read_text())
    if (fits["weights"]!=digest(WEIGHTS) or ranker["params"]!=digest(PARAMS)
            or ranker["procedure"]!=digest(HERE/"fit_reader.py")
            or ranker["source"]!=digest(Path(reader.__file__)) or ranker["data"]!=fits["data"]["sha256"]):
        raise ValueError("Changed 2.5 model or reader")
    return dict(parent=digest(preserved.PIN),files={p.name:digest(p) for p in paths},
                weights=fits["weights"],reader=ranker["params"])


def verify():
    pin = json.loads(PIN.read_text())
    if pin!=identity():
        raise ValueError("Unexpected 2.5 model or inference code")
    return pin


def correction(tok,text,before,choice,limit):
    count = before[2]
    if (preserved.protect(text,before)
            or not choice or choice not in text or len(tok.encode(choice))+1+count>limit):
        return
    after = completion(tok,choice,"grounded",limit-count)
    if after[1] and after[0]==choice:
        return after


class Decoder:
    def __init__(self,parent,params):
        self.parent,self.params = parent,params

    def attempt(self,mx,tok,ids,limit,planner=None):
        text = tok.decode(ids[2:-1])
        choice = reader.predict(self.params,text) if len(ids)<=384 else None
        if not choice:
            return None,None
        if planner is not None and planner(limit).check().max_tokens<limit:
            raise ValueError("Insufficient response budget")
        before = self.parent.generate(mx,tok,ids,limit)
        return before,correction(tok,text,before,choice,limit)

    def generate(self,mx,tok,ids,limit):
        before,after = self.attempt(mx,tok,ids,limit)
        if after is not None:
            return after[0],after[1],before[2]+after[2],after[3]
        return before or self.parent.generate(mx,tok,ids,limit)


def load(raw=False):
    pin = verify()
    net = (apple.language(WEIGHTS,pin["weights"]) if raw else
           Decoder(preserved.load(),json.loads(PARAMS.read_text())))
    if pin!=verify():
        raise ValueError("Model changed during load")
    return net
