"""Check and load Nano 1.4 without requiring older export directories."""
import json
from pathlib import Path

from model.nano.data import BASE
from model.nano11.sources import digest
from model.nano13 import runtime as previous

HERE = Path(__file__).parent
EXPORT = BASE/"1.4"
PARENT_TENSORS = 154
PARENT = "d3ac0e566d3a239631986445330796be62dccbdaf5418e7967f2cfb401d4068a"


def files():
    return {**previous.files(),**{f"nano14/{name}":digest(HERE/name) for name in
                                  ("head.py","layout.py","digits.py","features.py","runtime.py","__main__.py")}}


def verify(folder=EXPORT):
    meta = json.loads((folder/"meta.json").read_text())
    spec = meta["spec"]
    if (spec["parent"]!=PARENT or spec["files"]!=files()
            or spec["curriculum"]!=digest(HERE/"curriculum.json")
            or meta["step"]!=spec["total"] or meta["step"]<=0
            or meta["params"]!=65910431+meta["head_params"]
            or meta["sha256"]!=digest(folder/"model.safetensors")):
        raise ValueError("Incomplete or incompatible Nano 1.4 export")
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


def parent():
    meta = previous.verify()
    if meta["sha256"]!=PARENT:
        raise ValueError("Expected the original 1.3 parent")
    return previous.load(previous.EXPORT,meta)


def verify_parent(net):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    old = dict(tree_flatten(parent().parameters()))
    new = dict(tree_flatten(net.parent.parameters()))
    if (old.keys()!=new.keys() or any(new[k].dtype!=a.dtype or
            not mx.array_equal(a,new[k]).item() for k,a in old.items())):
        raise ValueError("Parent tensors changed")
    return len(old)
