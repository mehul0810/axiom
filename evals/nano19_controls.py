"""Collect only ungraded first answers to the independent 1.9 assessment."""
import json
from pathlib import Path

from evals import nano18_collect as trial,nano18_controls as controls,nano18_guard_worker as guard
from evals import nano18_worker,nano18_guard,public,public_worker,unseen19
from evals.nano12_controls import prompts,protocol,save
from model.nano11.sources import digest

FOLDER = public.CACHE/"nano19"
PINS = Path(__file__).with_name("nano19_controls.json")
QWEN = "qwen35-4b"
OLD = nano18_guard.KEY
BASE = nano18_worker.KEYS[0]


def path(key):
    return FOLDER/(key+".json")


def generate(key,rows):
    if key==QWEN:
        return dict(packet=protocol(rows),run=public.infer(key,prompts(rows)))
    if key==BASE:
        return dict(packet=protocol(rows),arms=controls.invoke(nano18_worker,rows))
    return dict(packet=protocol(rows),**controls.invoke(guard,rows,"fresh"))


def read(rows,pins):
    def load(key):
        data = json.loads(public_worker.verified(path(key),pins[key]))
        if data["packet"]!=protocol(rows):
            raise ValueError("Wrong comparison prompts")
        return data
    qwen = controls.validate(QWEN,load(QWEN),rows)
    language,trial18 = trial.validate(load(BASE),"unseen",rows,nano18_worker.checked())
    guarded = load(OLD)
    if guarded["identity"]!=guard.identity():
        raise ValueError("Changed 1.8-guarded")
    records = []
    for c,r,t in zip(rows,guarded["rows"],trial18["cases"],strict=True):
        nano18_guard.check_route(c,r,t)
        if any(r["original"][k]!=t[k] for k in nano18_guard.trial.COMPLETION):
            raise ValueError("Different 1.8 trial")
        records.append(dict(id=r["id"],prompt_tokens=r["prompt_tokens"],**r["guarded"]))
    return [dict(model=OLD,cases=records),language,qwen]


def main():
    rows = unseen19.cases()
    if len(rows)!=48 or len({r["id"] for r in rows})!=48:
        raise ValueError("Incomplete test")
    FOLDER.mkdir(mode=0o700,exist_ok=True)
    pins = {}
    for key in (QWEN,BASE,OLD):
        if not path(key).exists():
            print("Collecting",key,len(rows),flush=True)
            save(path(key),generate(key,rows))
        pins[key] = digest(path(key))
    read(rows,pins)
    if not PINS.exists():
        save(PINS,pins)
    if pins!=json.loads(PINS.read_text()):
        raise ValueError("Unexpected control files")


if __name__=="__main__":
    main()
