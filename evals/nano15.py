"""Audit the frozen 1.5 candidate against 1.3 and report 1.4 separately."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

SRC = str(Path(__file__).resolve().parents[1]/"src")
if SRC not in sys.path:
    sys.path.insert(0,SRC)

from axiom_models import pinned_snapshot
from evals import blind15, nano11_gate, nano12, nano13, nano14, public, public_worker
from evals import nano12_controls as base, nano13_worker, nano14_worker
from evals import nano15_controls as controls, nano15_worker as worker
from model.nano11.sources import digest
from model.nano12.prepare import REHEARSE

PACKETS = {"blind15":blind15.cases, **nano14.PACKETS}
PINS = Path(__file__).with_name("nano15_pins.json")
RESULTS = Path(__file__).with_name("nano15_results.json")
FAMILIAR = Path(__file__).with_name("nano15_familiar.json")
PARENTS = {**nano14.PARENTS,worker.KEY:worker.runtime.PARENT_TENSORS}


def baselines(which,cases):
    if which!="blind15":
        pins = json.loads(nano14.RESULTS.read_text())
        report = json.loads(public_worker.verified(nano14.output(which),pins[which]))
        nano14.check(which,cases,report)
        return report["models"]

    pins = json.loads(PINS.read_text())
    if set(pins)!=set(controls.MODELS):
        raise ValueError("Expected eight frozen controls")
    packet = base.protocol(cases)
    weights = {k:v[1] for k,v in public_worker.CHECKPOINTS.items()}
    weights.update(base.WEIGHTS)
    arms = []
    for name in controls.MODELS:
        path = controls.DIRECTORY/f"{name}.json"
        saved = json.loads(public_worker.verified(path,pins[name]))
        arm = saved["run"]
        info = arm["provenance"]
        if saved["packet"]!=packet or arm["model"]!=name:
            raise ValueError("Different model or question packet")
        if name in weights and info["weights"]!=weights[name]:
            raise ValueError("Wrong control checkpoint")
        if name=="qwen35-4b" and info["revision"]!=pinned_snapshot(name)[0]:
            raise ValueError("Wrong Qwen revision")
        if name in controls.WORKERS and (info!=controls.WORKERS[name].checked()
                or arm["parent_tensors"]!=PARENTS[name] or arm["mlx"]!=info["spec"]["mlx"]):
            raise ValueError("Unexpected Nano control")
        nano12.grades(cases,arm,False)
        arms.append(arm)
    return arms


def output(which):
    return public.CACHE/f"nano15-{which}.json"


def raw(which,cases,*,collect=False):
    """Keep the first completed inference through grading or verification failures."""
    pin = worker.checked()
    path = output(which).with_suffix(".raw.json")
    packet = base.protocol(cases)
    if collect and not path.exists():
        base.save(path,dict(packet=packet,candidate=controls.infer(worker,cases)))
    saved = json.loads(path.read_text())
    arm = saved["candidate"]
    if (saved["packet"]!=packet or arm["model"]!=worker.KEY or arm["provenance"]!=pin
            or arm["parent_tensors"]!=PARENTS[worker.KEY] or arm["mlx"]!=pin["spec"]["mlx"]
            or [r["id"] for r in arm["cases"]]!=[c["id"] for c in cases]):
        raise ValueError("Changed first inference")
    return arm


def check(which,cases,report):
    arms = report["models"]
    expected = dict(**base.protocol(cases),suite=which)
    if (any(report[k]!=v for k,v in expected.items())
            or tuple(m["model"] for m in arms)!=(*controls.MODELS,worker.KEY)
            or arms[:-1]!=baselines(which,cases)):
        raise ValueError("Changed comparison protocol or controls")
    first = raw(which,cases)
    graded = arms[-1]
    for a,b in zip(first["cases"],graded["cases"],strict=True):
        if b!={**a,**{k:b[k] for k in ("suite","passed","prompt_sha256")}}:
            raise ValueError("Changed first response")
    if graded!={**first,**{k:graded[k] for k in ("cases","scores","passed")}}:
        raise ValueError("Changed model identity")
    # Public code already ran in the original grading sandbox. Verify its pinned grades.
    return {m["model"]:nano11_gate.recount(cases,m,regrade=which!="expanded") for m in arms}


def run(which):
    if output(which).exists():
        raise FileExistsError(output(which))
    cases = PACKETS[which]()
    print("Running",which,len(cases),flush=True)
    candidate = raw(which,cases,collect=True)
    models = baselines(which,cases)
    nano12.grades(cases,candidate,which=="expanded")
    report = dict(**base.protocol(cases),suite=which,models=[*models,candidate])
    counts = check(which,cases,report)
    base.save(output(which),report)
    print(which,counts,digest(output(which)),flush=True)


def familiar(record):
    expected = dict(original=1024,**dict.fromkeys(REHEARSE,128))
    counts = record["counts"]
    if record["weights"]!=worker.checked()["weights"] or set(counts)!=set(expected):
        raise ValueError("Different familiar run or incomplete split")
    totals = Counter()
    for key,size in expected.items():
        row = counts[key]
        # The retention worker emits just total when the new head never acted.
        if (set(row) not in ({"total"},{"total","new_actions","changed","wins","losses"})
                or any(type(v) is not int or v<0 for v in row.values()) or row["total"]!=size):
            raise ValueError(f"Invalid familiar counts for {key}")
        affected = row.get("wins",0)+row.get("losses",0)
        if not affected<=row.get("changed",0)<=row.get("new_actions",0)<=size:
            raise ValueError(f"Invalid familiar change counts for {key}")
        totals.update(row)
    return {key:totals[key] for key in ("total","new_actions","changed","wins","losses")}


def changes(before,after):
    delta = nano11_gate.paired(before,after)
    delta["lost_ids"] = [a["id"] for a,b in zip(before,after,strict=True)
                         if a["passed"] and not b["passed"]]
    delta["unchanged_correct"] = sum(a["passed"] and b["passed"] and a["answer"]==b["answer"]
                                     for a,b in zip(before,after,strict=True))
    return delta


def eligible(fresh,complete,regressions):
    return (regressions==0 and fresh["losses"]==0 and fresh["wins"]>=24
            and complete["wins"]-complete["losses"]>=10
            and complete["improved_categories"]>=2 and complete["p"]<.05)


def assess():
    pins = json.loads(RESULTS.read_text())
    if set(pins)!=set(PACKETS)|{"familiar"}:
        raise ValueError("Incomplete report pins")
    dev = familiar(json.loads(public_worker.verified(FAMILIAR,pins["familiar"])))
    results = {}
    previous = correct = lost = 0
    for which,packet in PACKETS.items():
        cases = packet()
        report = json.loads(public_worker.verified(output(which),pins[which]))
        counts = check(which,cases,report)
        arms = report["models"]
        before,rejected,after = [arm["cases"] for arm in arms[-3:]]
        item = results[which] = dict(total=len(cases),counts=counts,**changes(before,after))
        vs14 = item["vs14"] = changes(rejected,after)
        # Isolate gains unique to the rejected checkpoint relative to the retained parent.
        unique = [b["id"] for a,b in zip(before,rejected,strict=True) if b["passed"] and not a["passed"]]
        vs14["unique_over_13"] = len(unique)
        vs14["lost_unique_ids"] = sorted(set(unique).intersection(vs14["lost_ids"]))
        if which=="blind15":
            if len(cases)!=240 or Counter(c["suite"] for c in cases)!=dict.fromkeys(blind15.SUITES,40):
                raise ValueError("Incomplete multi-step evaluation")
            pairs = {arm["model"]:nano13.pairs(arm["cases"]) for arm in arms}
            item["pairs"] = {k:sum(p["passed"] for p in rows) for k,rows in pairs.items()}
            item["scores"] = {arm["model"]:arm["scores"] for arm in arms}
            for entry,key in ((item,nano13_worker.KEY),(vs14,nano14_worker.KEY)):
                entry["pair_changes"] = nano11_gate.paired(pairs[key],pairs[worker.KEY])
                entry["gains"] = {s:item["scores"][worker.KEY][s]-item["scores"][key][s]
                                  for s in blind15.SUITES}
        else:
            previous += len(cases)
            correct += counts[nano13_worker.KEY]
            lost += item["losses"]
    if previous!=1446 or results["blind14"]["total"]!=400 or results["expanded"]["total"]!=70:
        raise ValueError("Incomplete historical evaluation")
    fresh = results["blind15"]
    regressions = lost+fresh["losses"]+dev["losses"]
    passed = eligible(fresh,fresh["pair_changes"],regressions)
    scale = (passed and results["blind14"]["counts"][worker.KEY]>=120
             and results["expanded"]["counts"][worker.KEY]>=7)
    return dict(results=results,historical_total=previous,historical_correct=correct,
                historical_regressions=lost,fresh_regressions=fresh["losses"],familiar=dev,
                regressions=regressions,pair_changes=fresh["pair_changes"],eligible=passed,
                scale_eligible=scale)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite",choices=(*PACKETS,"assess"))
    arg = parser.parse_args().suite
    if arg=="assess":
        print(json.dumps(assess(),indent=2))
    else:
        run(arg)
