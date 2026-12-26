"""Bind first decisions, standalone replies and the earlier preserved path before grading."""
import json
from pathlib import Path
from secrets import SystemRandom

from evals import nano18_controls as runner, nano24_preserved as old, nano24_retention as retention
from evals import nano25_controls as controls, nano25_worker as worker, nano25_raw_worker as language
from evals import public,public_worker
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano25 import runtime,train

PINS = Path(__file__).with_name("nano25_first.json")
FIRST = controls.CACHE/"first.json"
STANDALONE = controls.CACHE/"raw-fresh.json"
BLIND = controls.CACHE/"anonymous.json"
RATINGS = controls.CACHE/"ratings.json"
FRESH = ("new-broad","new-reading")
KEY, RAW = "axiom-nano-2.5",language.RAW


def inputs():
    groups,extra,previous = old.inputs()
    fresh = controls.packets()
    groups.update(confirmation=previous,extra=extra)
    if sum(map(len,groups.values()))!=5869:
        raise ValueError("Incomplete prior checks")
    groups.update(zip(FRESH,fresh.values(),strict=True))
    return groups


def identity(groups):
    runtime.verify()
    paths = [Path(m.__file__) for m in (worker,language,runner,old,old.grades,retention,controls)]
    paths += [Path(__file__),PINS.with_name("nano25.py"),runtime.PIN,controls.PINS,
              old.PINS,old.REPORT,old.grades.REPORT,old.grades.GRADES,train.PIN]
    return dict(groups=public.digest(groups),files={str(p.relative_to(public_worker.ROOT)):digest(p)
                                                   for p in paths})


def history():
    pins = json.loads(old.PINS.read_text())
    saved = json.loads(public_worker.verified(old.FIRST,pins["first"]))
    return dict(saved["groups"],confirmation=saved["confirmation"],extra=saved["retention"])


def validate(groups,actions):
    earlier = history()
    if set(actions)!=set(groups) or set(earlier)!=set(groups)-set(FRESH):
        raise ValueError("Different decision groups")
    for name,cases in groups.items():
        rows = actions[name]
        old.validate(cases,rows)
        if name in earlier:
            for row,prior in zip(rows,earlier[name],strict=True):
                if row["id"]!=prior["id"] or ("after" in row and "after" in prior):
                    raise ValueError("Changed a protected route or wrong prompt")
    return list(retention.review_items(groups["extra"],actions["extra"]))


def fresh(groups):
    return [c for k in FRESH for c in groups[k]]


def raw_rows(groups,record,stamp):
    run = record["run"]
    if record["identity"]!=stamp or run["weights"]!=runtime.verify()["weights"]:
        raise ValueError("Wrong generator or protocol")
    controls.old.validate(fresh(groups),run,RAW)
    tok = old.nano.Tokenizer()
    for case,row in zip(fresh(groups),run["cases"],strict=True):
        if (row["route"]!="language" or
                row["prompt_tokens"]!=len(old.nano.prompt_ids(tok,case["prompt"],384))):
            raise ValueError("Invalid raw context or generation")
    return run["cases"]


def collect():
    if any(p.exists() for p in (FIRST,PINS,BLIND,RATINGS)):
        raise FileExistsError("First decisions already collected")
    groups = inputs()
    train.verify()
    controls.read()
    stamp = identity(groups)
    if not STANDALONE.exists():
        run = runner.invoke(language,fresh(groups),str(runtime.WEIGHTS),runtime.verify()["weights"])
        save(STANDALONE,dict(identity=stamp,run=run))
    sha = digest(STANDALONE)
    raw_rows(groups,json.loads(public_worker.verified(STANDALONE,sha)),stamp)
    print("Frozen standalone answers",flush=True)
    tasks = [c for cases in groups.values() for c in cases]
    rows = runner.invoke(worker,tasks)
    if len(rows)!=len(tasks):
        raise ValueError("Incomplete replay")
    actions = {}
    start = 0
    for name,cases in groups.items():
        actions[name] = rows[start:start+len(cases)]
        start += len(cases)
    items = validate(groups,actions)
    order = [SystemRandom().sample(("before","after"),2) for _ in items]
    if identity(groups)!=stamp or digest(STANDALONE)!=sha:
        raise ValueError("Changed evaluation inputs")
    save(FIRST,dict(actions=actions,order=order))
    pins = dict(identity=stamp,first=digest(FIRST),raw=sha,pending=len(items))
    if items:
        save(BLIND,retention.anonymous(items,order))
        pins["blind"] = digest(BLIND)
    save(PINS,pins)
    print("Decisions",len(rows),"pending blind review",len(items))


def read():
    groups = inputs()
    pins = json.loads(PINS.read_text())
    if identity(groups)!=pins["identity"]:
        raise ValueError("Changed first test")
    record = json.loads(public_worker.verified(FIRST,pins["first"]))
    items = validate(groups,record["actions"])
    if (len(items)!=pins["pending"] or items and retention.anonymous(items,record["order"])
            !=json.loads(public_worker.verified(BLIND,pins["blind"]))):
        raise ValueError("Wrong blind packet")
    raw = raw_rows(groups,json.loads(public_worker.verified(STANDALONE,pins["raw"])),pins["identity"])
    return groups,record,raw,items


if __name__=="__main__":
    collect()
