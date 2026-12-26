"""Freeze separate reading controls for a post-trial grounding experiment."""
import json
from pathlib import Path

from evals import nano24_controls as first, nano24_confirmation as fresh, public, public_worker
from evals.nano12_controls import save,prompts,protocol
from model.nano11.sources import digest,normal
from model.nano24 import prepare

BASE,QWEN,CACHE = first.BASE,first.QWEN,first.CACHE
PINS = Path(__file__).with_suffix(".json")


def cases():
    rows = [dict(r,id="confirmation-"+str(i)) for i,r in enumerate(fresh.cases())]
    if (len(rows)!=40 or len({normal(c["prompt"]) for c in rows})!=40
            or len({c["pair"] for c in rows})!=20
            or any(c["suite"]!="instruction" or c["form"]!="literal" or not c["expected"]
                   or c["expected"] not in c["prompt"] for c in rows)
            or any(a["pair"]!=b["pair"] or a["expected"]==b["expected"]
                   for a,b in zip(rows[::2],rows[1::2],strict=True))):
        raise ValueError("Invalid confirmation packet")
    return rows


def check_split():
    pool,_ = prepare.read()
    held = first.reserve().exact | {normal(r[2]) for rows in pool.values() for r in rows}
    overlap = first.Filter(held)
    if any(overlap.matches(r["prompt"]) for r in cases()):
        raise ValueError("Confirmation overlaps an earlier task or training")


def identity():
    first.runtime.verify()
    paths = [Path(m.__file__) for m in (first,first.worker,first.runner,fresh,first.unseen22)]
    paths += [Path(__file__),first.PINS,first.runtime.PIN,first.HERE/"RECOVERY.md",
              first.HERE/"candidate.json",prepare.DATA/"manifest.json"]
    return dict(files={str(p.relative_to(public_worker.ROOT)):digest(p) for p in paths},
                packet=protocol(cases()),sha256=public.digest(cases()))


def read(collect=False):
    if collect:
        check_split()
    before = identity()
    pins = dict(identity=before,runs={})
    rows = cases()
    result = []
    for name in (BASE,QWEN):
        path = CACHE/("confirmation-"+name+".json")
        if collect and not path.exists():
            arm = (first.runner.invoke(first.worker,rows)[BASE] if name==BASE
                   else public.infer(QWEN,prompts(rows)))
            save(path,dict(identity=before,packet=protocol(rows),run=arm))
        pins["runs"][name] = digest(path)
        saved = json.loads(public_worker.verified(path,pins["runs"][name]))
        if saved["identity"]!=before:
            raise ValueError("Changed method")
        arm = first.runner.validate(QWEN,saved,rows) if name==QWEN else saved["run"]
        result.append(first.validate(rows,arm,name))
    if before!=identity():
        raise ValueError("Inputs changed")
    if collect:
        save(PINS,pins)
    if pins!=json.loads(PINS.read_text()):
        raise ValueError("Changed first answers")
    return result


if __name__=="__main__":
    read(collect=not PINS.exists())
