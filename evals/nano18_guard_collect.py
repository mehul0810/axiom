"""Keep the post-trial check independent from the first trial and its scores."""
import json
from pathlib import Path

from evals import guard18_cases,nano13_retention,nano18_collect as first,nano18_controls as controls
from evals import nano18_guard_worker as worker,public_worker
from evals.nano12_controls import protocol,save
from model.nano import __main__ as nano
from model.nano11.sources import digest

PINS = Path(__file__).with_name("nano18_guard_first.json")
MODES = ("fresh","public","retention")


def prompts():
    public = []
    for name,rows in first.packets():
        if name=="history":
            history = rows
        else:
            public.extend(rows)
    familiar = [dict(id=f"familiar-{i}",prompt=q)
                for i,(_,q,_) in enumerate(nano13_retention.turns(nano.Tokenizer()))]
    return dict(fresh=guard18_cases.cases(),public=public,retention=history+familiar)


def path(name):
    return first.FOLDER/f"guard-{name}.json"


def read(mode,rows,pin,identity):
    data = json.loads(public_worker.verified(path(mode),pin[mode]))
    if (data["packet"]!=protocol(rows) or data["identity"]!=identity
            or [c["id"] for c in data["rows"]]!=[c["id"] for c in rows]):
        raise ValueError("Different first responses or worker")
    return data["rows"]


def main():
    identity = worker.identity()
    inputs = prompts()
    controls.collect("guard",inputs["fresh"])
    for mode,rows in inputs.items():
        if not path(mode).exists():
            print("Checking",mode,len(rows),flush=True)
            run = controls.invoke(worker,rows,mode)
            save(path(mode),dict(packet=protocol(rows),**run))
    hashes = {k:digest(path(k)) for k in MODES}
    hashes["controls"] = controls.pins("guard")
    for mode,rows in inputs.items():
        read(mode,rows,hashes,identity)
    if not PINS.exists():
        save(PINS,hashes)
    if hashes!=json.loads(PINS.read_text()):
        raise ValueError("Different responses")


if __name__=="__main__":
    main()
