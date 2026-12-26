"""Stricter controls for both 2.8 trials. Independently replay any missing drafts."""
import json
import math
from pathlib import Path

from evals import nano28_retention as retention,public,public_worker
from evals.nano28_collect import old,controls,prev
from evals import nano28_recheck as recheck,nano28_extra as extra
from evals.nano12_controls import save
from model.nano11.sources import digest

PIN = Path(__file__).with_name("nano28_recheck.json")
CACHE = extra.CACHE/"recheck.json"


def validate(row):
    before = row["before"]
    if (set(row)!={"index","before"} or type(row["index"]) is not int
            or set(before)!=old.history.trial.old.FIELDS|{"id","prompt_tokens"}
            or not isinstance(before["answer"],str) or not isinstance(before["route"],str)
            or not before["route"].strip() or type(before["prompt_tokens"]) is not int
            or not 0<before["prompt_tokens"]<=2048 or type(before["generation_tokens"]) is not int
            or not 0<before["generation_tokens"]<=384 or before["finish_reason"] not in ("stop","length")):
        raise ValueError("Invalid archived answer or route")


def restore(packet,missing,collect=False):
    """Prove 2.7 abstained before substituting independently executed 2.6."""
    cases = [packet[i][1] for i in missing]
    policy = controls.check.review(controls.reading)
    if (any(not 0<=i<6029 for i in missing) or
            any(True for _ in old.history.proposals(cases,policy))):
        raise ValueError("Cannot substitute parent")
    stamp = dict(first=digest(extra.PINS),worker=digest(Path(recheck.__file__)),
                 packet=public.digest(cases),indices=missing)
    if collect:
        if PIN.exists() or CACHE.exists():
            raise FileExistsError(CACHE)
        replies = controls.runner.invoke(recheck,cases,"prior")
        save(CACHE,dict(identity=stamp,replies=replies))
        save(PIN,dict(identity=stamp,sha=digest(CACHE)))
    pin = json.loads(PIN.read_text())
    data = json.loads(public_worker.verified(CACHE,pin["sha"]))
    if pin["identity"]!=stamp or data["identity"]!=stamp:
        raise ValueError("Unverified parent responses")
    pins = json.loads(old.PINS.read_text())
    prior = json.loads(public_worker.verified(old.history.path(),pins["history"]))
    if prior["packet"]!=public.digest(packet[:6029]) or prior["identity"]!=pins["identity"]:
        raise ValueError("Wrong 2.6 archive")
    archive = {item["index"]:item for item in prior["proposals"]}
    backup = {}
    for i,row in zip(missing,data["replies"],strict=True):
        validate(dict(index=i,before=row))
        if i in archive:
            item = archive[i]
            expected = retention.parent.recovery.restore(packet[i][1]["prompt"],item["before"],item["after"])
            if expected!={k:row[k] for k in old.history.trial.old.FIELDS}:
                raise ValueError("Different guarded reply")
        backup[i]=row
    return backup


def replay(model,packet,attempts,recorded):
    for row in attempts:
        validate(row)
    logs = retention.replay(model,packet,attempts,recorded)
    if any(r["matched"]!=r["proposals"] for r in logs.values()):
        raise ValueError("Unresolved archived control")
    return logs


def losses(run):
    lengths = run["lengths"]
    if not lengths or any(type(n) is not int or not 1<=n<=383 for n in lengths):
        raise ValueError("Invalid document target count")
    for name in ("before","after"):
        values = run[name]
        if (len(values)!=len(lengths) or any(type(x) not in (int,float)
                or not math.isfinite(x) or x<=0 for x in values) or not math.isfinite(sum(values))):
            raise ValueError("Invalid per-document loss")


def raw(run):
    losses(run)
    return retention.raw(run)


def indices(module):
    pin = json.loads(module.PINS.read_text())
    data = json.loads(public_worker.verified(module.CACHE/"history.json",pin["runs"]["history"]))
    if pin["identity"]!=data["identity"]:
        raise ValueError("Changed proposal indices")
    return {r["index"] for r in data["run"]}


if __name__=="__main__":
    packet = extra.trial.collect.history()
    wanted = indices(extra.trial.collect)
    wanted.update(i for i,*_ in old.history.proposals([c for _,c in packet],extra.reader()))
    missing = sorted(i for i in wanted-indices(prev) if i<6029)
    restore(packet,missing,collect=not PIN.exists())
    print("Rechecked",len(missing),"previously unrecorded replies")
