"""Direct neural generation and separate optional routing. No number parser."""
import re
from .fit import Pilot,FIT,WEIGHTS,SEAL,read,digest,p
from model.nano42.runtime import requested as call_requested


def numeric(text):
    return not call_requested(text) and bool(re.search(
        r"\b(?:integer|signed number|number only|numeric answer|how many|how much)\b",text,re.I))


def load():
    from model.nano42.network import attach
    fit = read(FIT)
    seal = read(SEAL)
    if (digest(SEAL)!=fit["seal"] or digest(WEIGHTS)!=fit["weights"]
            or Pilot().verify()["weights"]!=seal["identity"]["parent"]["parent"]
            or any(digest(p.ROOT/k)!=sha for k,sha in seal["identity"]["files"].items())):
        raise ValueError("Changed weights or source")
    net = Pilot().load()
    decoder = attach(net).restore(WEIGHTS)
    decoder.tok = net.tok
    return decoder
