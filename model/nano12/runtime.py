"""A standalone 1.2 export carries its original decoder and the trained span head."""
import json
from pathlib import Path

from model.nano.data import BASE
from model.nano11.sources import digest
from model.nano_lab.engine import PARENT_SHA

HERE = Path(__file__).parent
EXPORT = BASE/"1.2"


def files():
    return {f:digest(HERE.parent/f) for f in
            ("nano/model.py","nano/config.json","nano/tokenizer.py","nano/vocab.json","nano/__main__.py",
             "nano12/pointer.py","nano12/spans.py","nano12/runtime.py")}


def verify(folder=EXPORT):
    meta = json.loads((folder/"meta.json").read_text())
    spec = meta["spec"]
    if (spec["parent"]!=PARENT_SHA or spec["files"]!=files()
            or spec["curriculum"]!=digest(HERE/"curriculum.json")
            or meta["step"]!=spec["total"] or meta["step"]<=0
            or meta["params"]!=65389057+meta["head_params"]
            or meta["sha256"]!=digest(folder/"model.safetensors")):
        raise ValueError("Incomplete or incompatible Nano 1.2 export")
    return meta


def load(folder,meta):
    import mlx.core as mx
    from model.nano.model import Decoder
    from .pointer import Decoder as SpanDecoder

    net = SpanDecoder(Decoder("fp16"))
    net.load_weights(str(folder/"model.safetensors"),strict=True)
    net.eval()
    mx.eval(net.parameters())
    if net.count()!=meta["params"]:
        raise ValueError("Wrong Nano 1.2 parameter count")
    return net


def generate(mx,net,tok,ids,limit):
    return generate_counted(mx,net,tok,ids,limit)[:2]


def generate_counted(mx,net,tok,ids,limit):
    """Decode a single action. Copied output observes the same BPE and EOS budget."""
    from model.nano.__main__ import generate_counted as language_generate
    span = net.span(tok.decode(ids[2:-1]))
    if span is None:
        return language_generate(mx,net.language,tok,ids,limit)
    answer = tok.encode(span)
    return tok.decode(answer[:limit]),len(answer)<limit,min(limit,len(answer)+1)
