"""Opt-in adapter. A deferral executes the preserved 2.2 path with its original budget."""
from importlib.metadata import version
import json
from pathlib import Path

from model.nano import __main__ as nano
from model.nano.data import ROOT
from model.nano11.sources import digest
from model.nano21 import runtime as generator
from model.nano22 import preserved
from . import programs, reading, router, transform, writing

HERE = Path(__file__).parent
PIN = HERE/"candidate.json"
FIT = nano.BASE/"experiment23"/"guarded"
SPECIALISTS = dict(program=programs, reading=reading, writing=writing, transform=transform)
FILES = ("router.safetensors","decoders.json")
INHERIT = ("inherit",None)


def identity():
    paths = [Path(m.__file__) for m in (*SPECIALISTS.values(), router, preserved, preserved.trial,
                                        preserved.trial.phrases)]
    paths.extend([Path(__file__),HERE/"__main__.py",generator.PIN,preserved.trial.PIN])
    mapping = preserved.trial.RUN/"balanced"/"phrases.json"
    base = generator.verify()
    previous = json.loads(preserved.trial.PIN.read_text())
    if (digest(mapping)!=previous["arms"]["balanced"]["phrases"]
            or previous["identity"]["parent"]!=base["weights"]):
        raise ValueError("Unexpected preserved model")
    return dict(parent=base["weights"], mapping=digest(mapping), mlx=version("mlx"),
                sources={str(p.relative_to(ROOT)):digest(p) for p in paths})


def verify():
    pin = json.loads(PIN.read_text())
    if pin["identity"]!=identity() or pin["files"]!={name:digest(FIT/name) for name in FILES}:
        raise ValueError("Unexpected Nano 2.3 runtime, generator or adapter")
    return pin


def completion(tok,answer,route,cap):
    encoded = tok.encode(answer)
    return tok.decode(encoded[:cap]), len(encoded)<cap, min(len(encoded)+1,cap), route


class Decoder:
    def __init__(self,parent,net,states):
        self.parent,self.net,self.states = parent,net,states
        self.tok = nano.Tokenizer()

    def propose(self,text):
        if (not isinstance(text,str) or not 1<=len(text)<=2048
                or not text.replace("\n"," ").isprintable()):
            return INHERIT
        matches = []
        for route,module in SPECIALISTS.items():
            answer = module.predict(self.states[route],text)
            if answer:
                matches.append((route,answer))
        if len(matches)!=1 or self.parent.decide(text)[0] not in ("fallback","header"):
            return INHERIT
        route,answer = matches[0]
        try:
            ids = nano.prompt_ids(self.tok,text,384)
        except ValueError:
            return INHERIT
        if router.eligible(self.parent.language,self.net,ids,route):
            return route,answer
        return INHERIT


def load():
    pin = verify()
    parent = preserved.load()
    net = router.head()
    net.load_weights(str(FIT/FILES[0]),strict=True)
    net.eval()
    import mlx.core as mx
    mx.eval(net.parameters())
    states = json.loads((FIT/FILES[1]).read_text())
    if set(states)!=set(SPECIALISTS) or pin!=verify():
        raise ValueError("Nano 2.3 changed during load")
    return Decoder(parent,net,states)


def generate_counted(mx,net,tok,ids,limit):
    route,answer = net.propose(tok.decode(ids[2:-1]))
    if route=="inherit":
        return generator.generate_counted(mx,net.parent,tok,ids,limit)
    return completion(tok,answer,route,limit)
