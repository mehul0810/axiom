"""Check disjoint packets and freeze controls before fitting."""
import json
from pathlib import Path

from evals import nano18_controls as runner, nano24_controls as old, nano24_confirm_controls as extra
from evals import nano25_parent as worker, public, public_worker, unseen22, unseen25
from evals.nano12_controls import protocol, prompts, save
from model.nano11.sources import digest, normal
from model.nano21.prepare import Filter
from model.nano24 import preserved, prepare as prior

QWEN = old.QWEN
PINS = Path(__file__).with_suffix(".json")
CACHE = public.CACHE/"nano25"
PLAN = public_worker.ROOT/"model/nano25/PLAN.md"


def packets():
    groups = dict(broad=unseen25.cases(),reading=unseen25.comprehension())
    all_rows = [c for group in groups.values() for c in group]
    if ([c["suite"] for c in all_rows]!=["instruction"]*20+["implementation"]*20+["instruction"]*40
            or len({c["id"] for c in all_rows})!=80 or len({normal(c["prompt"]) for c in all_rows})!=80
            or any(len(rows)!=40 or len({c["pair"] for c in rows})!=20 or
                   any(a["pair"]!=b["pair"] for a,b in zip(rows[::2],rows[1::2],strict=True))
                   for rows in groups.values())):
        raise ValueError("Missing or duplicate pair")
    return groups


def reserve():
    previous = prior.read()[0]
    held = old.reserve().exact | {normal(c["prompt"]) for c in extra.cases()}
    historical = Filter(held | {normal(r[2]) for group in previous.values() for r in group})
    fresh = {normal(c["prompt"]) for rows in packets().values() for c in rows}
    if any(historical.matches(q) for q in fresh):
        raise ValueError("Fresh test overlaps earlier material")
    return Filter(held | fresh | {normal(r[2]) for r in previous["dev"]})


def identity(rows):
    preserved.verify()
    paths = [Path(m.__file__) for m in (worker,runner,unseen22,unseen25,old,extra)]
    paths += [Path(__file__),preserved.PIN,PLAN,prior.DATA/"manifest.json"]
    return dict(procedure=protocol(rows),tasks=public.digest(rows),
                files={str(p.relative_to(public_worker.ROOT)):digest(p) for p in paths})


def read(collect=False):
    rows = [c for group in packets().values() for c in group]
    stamp = identity(rows)
    if collect:
        if PINS.exists():
            raise FileExistsError(PINS)
        CACHE.mkdir(mode=0o700,parents=True,exist_ok=True)
        print("Reserved",len(reserve().exact),flush=True)
    results = {}
    pins = dict(identity=stamp,runs={})
    for name in ("parents",QWEN):
        path = CACHE/(name+".json")
        if collect and not path.exists():
            print("Collecting",name,flush=True)
            arm = runner.invoke(worker,rows) if name=="parents" else public.infer(QWEN,prompts(rows))
            save(path,dict(identity=stamp,packet=stamp["procedure"],run=arm))
        pins["runs"][name] = digest(path)
        record = json.loads(public_worker.verified(path,pins["runs"][name]))
        if record["identity"]!=stamp or record["packet"]!=stamp["procedure"]:
            raise ValueError("Control inputs changed")
        arms = record["run"] if name=="parents" else {QWEN:runner.validate(QWEN,record,rows)}
        for k in worker.NAMES if name=="parents" else [QWEN]:
            results[k] = old.validate(rows,arms[k],k)
    if identity(rows)!=stamp:
        raise ValueError("Changed procedure")
    if collect:
        save(PINS,pins)
    if pins!=json.loads(PINS.read_text()):
        raise ValueError("Changed controls")
    return results


if __name__=="__main__":
    read(collect=not PINS.exists())
