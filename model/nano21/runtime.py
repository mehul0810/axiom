"""Opt-in Nano 2.1 decoding. The raw language model has no parent dependency."""
import json
from pathlib import Path

from model.nano import __main__ as nano
from model.nano11.sources import digest
from . import apple

HERE = Path(__file__).parent
EXPORT = nano.BASE/"2.1"
PIN = HERE/"candidate.json"
WEIGHTS = "model.safetensors"
ROUTES = ("fallback", "instruction", "program", "header")


def sources(raw):
    paths = [HERE/k for k in ("__init__.py", "__main__.py", "runtime.py", "apple.py")]
    paths.extend(HERE.parent/"nano"/k for k in ("__main__.py","model.py","tokenizer.py","vocab.json","config.json"))
    if not raw:
        paths.extend([HERE/"reading.py", HERE/"coding.py", HERE.parent/"nano20"/"candidate.json"])
    return {str(p.relative_to(HERE.parent)):digest(p) for p in paths}


def verify(*, raw=False, folder=EXPORT, check_weights=True):
    pin = json.loads(PIN.read_text())
    if (pin["raw" if raw else "integrated"] != sources(raw)
            or pin["weights"] != pin["arms"]["revised"]["stages"][-1]["sha256"]):
        raise ValueError("Changed Nano 2.1 runtime or package identity")
    if check_weights and digest(folder/WEIGHTS)!=pin["weights"]:
        raise ValueError("Changed Nano 2.1 weights")
    if not raw and check_weights:
        apple.verify_previous()
    return pin


class Decoder:
    def __init__(self, language, previous):
        self.language = language
        self.previous = previous

    def decide(self, text):
        from . import coding, reading
        answer = reading.predict(text)
        if answer is not None:
            return "instruction", answer
        if "(" in text:
            choice = coding.propose(text)
            if choice:
                if choice[0]=="program":
                    return choice
                # Retain a prior specialist solution over a speculative body.
                old = self.previous
                for _ in range(2):
                    route, _value = old.decide(text)
                    if route == "language":
                        return choice
                    if route != "fallback":
                        return "fallback", None
                    old = old.previous
                if old.decide(text)[0] in ("parent", "language"):
                    return choice
        return "fallback", None


def load(*, raw=False, compact=True, folder=EXPORT):
    pin = verify(raw=raw, folder=folder, check_weights=False)
    previous = None if raw else apple.previous()
    language = apple.language(folder/WEIGHTS, pin["weights"], compact=compact)
    if pin != verify(raw=raw, folder=folder, check_weights=False):
        raise ValueError("Nano 2.1 changed during load")
    return Decoder(language, previous)


def generate_counted(mx, net, tok, ids, limit, *, raw=False):
    if raw:
        return (*nano.generate_counted(mx, net.language, tok, ids, limit), "language")
    from model.nano20 import runtime as old
    from . import coding
    text = tok.decode(ids[2:-1])
    route, value = net.decide(text)
    if route == "fallback":
        return (*old.generate_counted(mx, net.previous, tok, ids, limit)[:3], route)
    encoded = tok.encode(value)
    if route == "header":
        # Supply only text extracted from the prompt. It consumes output budget.
        if len(encoded) >= limit:
            return tok.decode(encoded[:limit]), False, limit, route
        suffix, stop, count = nano.generate_counted(mx, net.language, tok, ids+encoded, limit-len(encoded))
        answer = value+suffix
        if not coding.valid(answer, value):
            # A rejected draft consumes its original budget. Never take a second sample.
            answer = tok.decode(tok.encode("Unable to produce a valid function.")[:limit])
        return answer, stop, len(encoded)+count, route
    return tok.decode(encoded[:limit]), len(encoded)<limit, min(len(encoded)+1,limit), route
