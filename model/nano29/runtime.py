"""Standalone neural inference. Load only the inherited language weights and final block."""
import json
from pathlib import Path

from model.nano.data import BASE,ROOT
from model.nano11.sources import digest
from model.nano21 import apple

HERE = Path(__file__).parent
PIN = HERE/"candidate.json"
FIT = HERE/"fit.json"
PARENT = BASE/"experiment28/fit/language.safetensors"
MODEL = BASE/"experiment29/fit/residual.safetensors"


def identity():
    fit = json.loads(FIT.read_text())
    files = ["nano/model.py","nano/config.json","nano/tokenizer.py","nano/vocab.json","nano/__main__.py",
             "nano21/apple.py","nano_lab/extension.py","nano29/runtime.py","nano29/__main__.py",
             "nano29/fit.json","nano29/data.json","nano29/train.py","nano28/candidate.json"]
    paths = {name:digest(ROOT/"model"/name) for name in files}
    parent,weights = digest(PARENT),digest(MODEL)
    if (fit["weights"]!=weights or fit["identity"]["parent"]!=parent
            or json.loads((HERE.parent/"nano28/candidate.json").read_text())["weights"]!=parent):
        raise ValueError("Unexpected Nano generator or residual block")
    return dict(files=paths,parent=parent,weights=weights,margin=fit["best"]["margin"],params=fit["params"])


def verify():
    pin = json.loads(PIN.read_text())
    if pin!=identity():
        raise ValueError("Changed standalone model")
    return pin


def load():
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from model.nano_lab.extension import Extended,Block
    pin = verify()
    base = apple.language(PARENT,pin["parent"])
    layer = Block()
    layer.load_weights(str(MODEL),strict=True)
    layer.eval()
    mx.eval(layer.parameters())
    count = base.count()+sum(w.size for _,w in tree_flatten(layer.parameters()))
    if count!=pin["params"] or pin!=verify():
        raise ValueError("Changed standalone decoder")
    return Extended(base,layer,pin["margin"])
