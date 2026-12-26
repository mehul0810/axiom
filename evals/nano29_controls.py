"""Freeze two reviewed packets, reject overlaps and collect isolated baselines."""
import json
from pathlib import Path
import sys

from evals import nano28_extra as extra, nano29_refs as refs, public, public_worker, unseen29
from evals.nano12_controls import prompts, protocol, save
from model.nano11.sources import digest, normal
from model.nano21.prepare import Filter

PIN = refs.HERE/"nano29_samples.json"
BASE = extra.initial.RAW
SAMPLES = ("fresh","confirm")


def packets():
    groups = {k:unseen29.cases(k) for k in SAMPLES}
    for rows in groups.values():
        if (len(rows)!=80 or len({r["pair"] for r in rows})!=40 or
                [r["task"] for r in rows]!=["language"]*40+["extraction","calculation"]*12+["code"]*16
                or any(a["pair"]!=b["pair"] or a["expected"]==b["expected"]
                       for a,b in zip(rows[::2],rows[1::2],strict=True))
                or any(r["suite"]!="instruction" or r["form"]!="literal" or
                       not isinstance(r["expected"],str) or not r["expected"].strip() for r in rows)):
            raise ValueError("Invalid independent packet")
    rows = groups["fresh"]+groups["confirm"]
    if any(len({normal(r[k]) for r in rows})!=160 for k in ("prompt",)) or len({r["id"] for r in rows})!=160:
        raise ValueError("Repeated assessment")
    return groups,rows


def identity(rows):
    files = [Path(__file__),Path(unseen29.__file__),refs.HERE.parent/"test_unseen29.py",
             refs.PLAN,Path(extra.__file__),extra.PINS,extra.prepare.PIN]
    return dict(tasks=public.digest(rows),protocol=protocol(rows),files=extra.prepare.prior.old.files(files))


def verify(freeze=False):
    groups,rows = packets()
    stamp = identity(rows)
    if freeze:
        if PIN.exists():
            raise FileExistsError(PIN)
        blocked = Filter({normal(r["prompt"]) for r in groups["fresh"]+extra.transfer()})
        if any(blocked.matches(c["prompt"]) for c in groups["confirm"]):
            raise ValueError("Cross-sample overlap")
        if any(Filter({normal(r["prompt"]) for r in extra.transfer()}).matches(c["prompt"]) for c in groups["fresh"]):
            raise ValueError("Transfer overlap")
        report = extra.screen(rows,extra.prepare.read())
        if stamp!=identity(packets()[1]):
            raise ValueError("Changed questions")
        save(PIN,dict(identity=stamp,screen=report))
    if json.loads(PIN.read_text())["identity"]!=stamp:
        raise ValueError("Unmatched assessment")
    return groups,rows


def baseline(key,collect=False):
    from evals import nano29_worker as worker
    _,rows = verify()
    if key in refs.PEERS:
        return refs.reference(key,"independent",rows,collect)
    if key not in (BASE,refs.QWEN):
        raise ValueError("Unknown baseline")
    old = key==BASE
    if old:
        rows = rows+extra.transfer()
    pin = refs.HERE/("nano29_"+key+".json")
    path = refs.CACHE/(key+".json")
    stamp = dict(frozen=digest(PIN),worker=digest(Path(worker.__file__)),tasks=public.digest(rows))
    runner = refs.previous.runner
    if collect:
        if pin.exists() or path.exists():
            raise FileExistsError(key)
        run = runner.invoke(worker,rows,key) if old else public.infer(key,prompts(rows))
        save(path,dict(identity=stamp,packet=protocol(rows),run=run))
        save(pin,dict(identity=stamp,sha=digest(path)))
    record = json.loads(pin.read_text())
    data = json.loads(public_worker.verified(path,record["sha"]))
    if record["identity"]!=stamp or data["identity"]!=stamp or data["packet"]!=protocol(rows):
        raise ValueError("Unmatched baseline")
    if not old:
        arm = runner.validate(key,data,rows)
        if arm["provenance"]!=refs.previous.read("fresh")[key]["provenance"]:
            raise ValueError("Different Qwen reference")
    return refs.previous.validate(rows,data["run"],key)


if __name__=="__main__":
    for key in sys.argv[1:]:
        if key=="freeze":
            verify(True)
        else:
            print("Collect",key,flush=True)
            baseline(key,True)
        print("Verified",key,flush=True)
