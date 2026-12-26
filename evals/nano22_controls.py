"""Seal first responses to a new, independent packet before either pilot fit."""
import json
from pathlib import Path

from evals import nano18_controls as runner, nano19, nano21_collect, nano21_worker as parent
from evals import public, public_worker, unseen22
from evals.nano12_controls import prompts, protocol, save
from model.nano11.sources import digest, normal

ROOT = Path(__file__).parent
CACHE = public.CACHE/"nano22"
PINS = ROOT/"nano22_controls.json"
QWEN = "qwen35-4b"
FILES = ("nano21.json","qwen.json")


def packet():
    cases = unseen22.cases()
    if (len({c["id"] for c in cases})!=40 or len({normal(c["prompt"]) for c in cases})!=40
            or [c["suite"] for c in cases]!=["instruction"]*20+["implementation"]*20):
        raise ValueError("Incomplete or duplicate transfer packet")
    return cases


def read():
    cases = packet()
    pins = json.loads(PINS.read_text())
    if pins["source"]!=digest(Path(unseen22.__file__)) or pins["protocol"]!=protocol(cases):
        raise ValueError("The transfer protocol changed")
    nano,qwen = [json.loads(public_worker.verified(CACHE/k,pins[k])) for k in FILES]
    rows = nano21_collect.validate("pilot",cases,nano,parent.checked())
    return [nano19.unpack(key,rows) for key in (parent.KEY,parent.BASE)]+[runner.validate(QWEN,qwen,cases)]


def main():
    cases = packet()
    CACHE.mkdir(mode=0o700,parents=True,exist_ok=True)
    checks = dict(protocol=protocol(cases),source=digest(Path(unseen22.__file__)))
    if PINS.exists():
        read()
        return
    for name in FILES:
        path = CACHE/name
        if not path.exists():
            print("Collecting",name,flush=True)
            run = (runner.invoke(parent,cases,"both") if name==FILES[0] else
                   dict(run=public.infer(QWEN,prompts(cases))))
            save(path,dict(packet=checks["protocol"],**run))
        checks[name] = digest(path)
    if checks["source"]!=digest(Path(unseen22.__file__)) or checks["protocol"]!=protocol(packet()):
        raise ValueError("Packet changed during control collection")
    save(PINS,checks)
    read()


if __name__=="__main__":
    main()
