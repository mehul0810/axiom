"""Versioned 1.5 export with the same frozen 1.3 base as the 1.4 experiment."""
import json
from pathlib import Path

from model.nano.data import BASE
from model.nano11.sources import digest
from model.nano13 import runtime as previous
from model.nano14.runtime import PARENT,PARENT_TENSORS,parent,verify_parent

HERE = Path(__file__).parent
EXPORT = BASE/"1.5"


def files():
    paths = ["nano14/digits.py","nano14/runtime.py","nano14/__main__.py"]
    paths.extend("nano15/"+f for f in ("head.py","features.py","runtime.py","__main__.py"))
    return {**previous.files(),**{p:digest(HERE.parent/p) for p in paths}}


def verify(folder=EXPORT):
    meta = json.loads((folder/"meta.json").read_text())
    spec = meta["spec"]
    if (spec["parent"]!=PARENT or spec["files"]!=files()
            or spec["curriculum"]!=digest(HERE/"curriculum.json")
            or meta["step"]!=spec["total"] or meta["step"]<=0
            or meta["params"]!=65910431+meta["head_params"]
            or meta["sha256"]!=digest(folder/"model.safetensors")):
        raise ValueError("Incomplete or incompatible Nano 1.5 export")
    return meta


def load(folder,meta):
    import mlx.core as mx
    from model.nano.model import Decoder
    from model.nano12.pointer import Decoder as Parent
    from model.nano13.head import Decoder as Span
    from .head import Decoder as Current
    net = Current(Span(Parent(Decoder("fp16"))))
    net.load_weights(str(folder/"model.safetensors"),strict=True)
    net.eval()
    mx.eval(net.parameters())
    if net.count()!=meta["params"]:
        raise ValueError("Unexpected parameter count")
    return net
