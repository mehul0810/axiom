"""Collect ungraded first answers for the fresh comparison before the new fit."""
import json
from pathlib import Path

from evals import nano18_controls as controls,nano19 as old,nano19_collect as previous
from evals import nano19_worker as parent,public,public_worker,unseen20
from evals.nano12_controls import prompts,protocol,save
from model.nano11.sources import digest

FOLDER = public.CACHE/"nano20"
PINS = Path(__file__).with_name("nano20_controls.json")
QWEN = "qwen35-4b"
FILES = ("nano19.json","qwen.json")


def read(cases,pins):
    def packet(file):
        return json.loads(public_worker.verified(FOLDER/file,pins[file]))
    prior = packet(FILES[0])
    if prior["packet"]!=protocol(cases):
        raise ValueError("Different transfer prompts")
    rows = previous.validate("fresh",cases,prior,parent.checked())
    return [old.unpack(parent.KEY,rows),old.unpack(parent.BASE,rows),
            controls.validate(QWEN,packet(FILES[1]),cases)]


def main():
    cases = unseen20.cases()
    if len(cases)!=60 or len({c["id"] for c in cases})!=60:
        raise ValueError("Incomplete test")
    FOLDER.mkdir(mode=0o700,parents=True,exist_ok=True)
    if not (FOLDER/FILES[0]).exists():
        print("Capturing Nano 1.9 and its generator",flush=True)
        save(FOLDER/FILES[0],dict(packet=protocol(cases),**controls.invoke(parent,cases,"both")))
    if not (FOLDER/FILES[1]).exists():
        print("Capturing raw Qwen",flush=True)
        save(FOLDER/FILES[1],dict(packet=protocol(cases),run=public.infer(QWEN,prompts(cases))))
    pins = {k:digest(FOLDER/k) for k in FILES}
    read(cases,pins)
    if not PINS.exists():
        save(PINS,pins)
    if pins!=json.loads(PINS.read_text()):
        raise ValueError("Changed control answers")


if __name__=="__main__":
    main()
