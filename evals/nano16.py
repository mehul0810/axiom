"""Recount both Nano 1.6 policies, preserving all original first answers."""
import argparse
from collections import Counter
import json
from pathlib import Path

from axiom_models import pinned_snapshot
from evals import blind16,nano11_gate,nano12,nano13,nano15,public,public_worker
from evals import nano12_controls as base,nano16_controls as controls,nano16_worker as worker
from model.nano11.sources import digest
from model.nano12.prepare import REHEARSE

PACKETS = {"blind16":blind16.cases,**nano15.PACKETS}
PINS = Path(__file__).with_name("nano16_pins.json")
RESULTS = PINS.with_name("nano16_results.json")
FAMILIAR = PINS.with_name("nano16_familiar.json")


def output(name):
    return public.CACHE/f"nano16-{name}.json"


def controls_for(name,cases):
    if name!="blind16":
        pins = json.loads(nano15.RESULTS.read_text())
        report = json.loads(public_worker.verified(nano15.output(name),pins[name]))
        nano15.check(name,cases,report)
        return report["models"]
    pins = json.loads(PINS.read_text())
    if set(pins)!=set(controls.MODELS):
        raise ValueError("Incomplete controls")
    weights = {k:v[1] for k,v in public_worker.CHECKPOINTS.items()}
    weights.update(base.WEIGHTS)
    models = []
    for key in controls.MODELS:
        path = controls.DIRECTORY/f"{key}.json"
        saved = json.loads(public_worker.verified(path,pins[key]))
        arm = saved["run"]
        info = arm["provenance"]
        if saved["packet"]!=base.protocol(cases) or arm["model"]!=key:
            raise ValueError("Different control packet or model")
        if key in weights and info["weights"]!=weights[key]:
            raise ValueError("Unexpected raw control")
        if key=="qwen35-4b" and info["revision"]!=pinned_snapshot(key)[0]:
            raise ValueError("Unexpected Qwen comparison")
        if key in controls.WORKERS and (info!=controls.WORKERS[key].checked()
                or arm["parent_tensors"]!=nano15.PARENTS[key] or arm["mlx"]!=info["spec"]["mlx"]):
            raise ValueError("Unexpected Nano control")
        nano12.grades(cases,arm,False)
        models.append(arm)
    return models


def raw(name,cases,pin,collect=False):
    path = output(name).with_suffix(".raw.json")
    if collect and not path.exists():
        print("Collecting",name,len(cases),flush=True)
        arms = controls.infer(worker,cases)
        base.save(path,dict(packet=base.protocol(cases),arms=arms))
    saved = json.loads(path.read_text())
    if saved["packet"]!=base.protocol(cases):
        raise ValueError("Changed decoding protocol")
    for arm,key,mode in zip(saved["arms"],worker.KEYS,("fixed","adaptive"),strict=True):
        if (arm["provenance"]!=pin or arm["mode"]!=mode or arm["model"]!=key or arm["mlx"]!=pin["mlx"]
                or [r["id"] for r in arm["cases"]]!=[c["id"] for c in cases]):
            raise ValueError("Changed candidate")
    return saved["arms"]


def check(name,cases,report,pin):
    arms = report["models"]
    if (report!={**base.protocol(cases),"suite":name,"models":arms}
            or arms[:-2]!=controls_for(name,cases)):
        raise ValueError("Changed controls or settings")
    for first,graded in zip(raw(name,cases,pin),arms[-2:],strict=True):
        if graded!={**first,**{k:graded[k] for k in ("cases","scores","passed")}}:
            raise ValueError("Changed arm metadata")
        for old,new,parent in zip(first["cases"],graded["cases"],arms[-3]["cases"],strict=True):
            if new!={**old,**{k:new[k] for k in ("suite","passed","prompt_sha256")}}:
                raise ValueError("Changed first response")
            if type(old["action"]) is not bool or (not old["action"] and
                    any(old[k]!=parent[k] for k in ("answer","finish_reason","generation_tokens"))):
                raise ValueError("Fallback differs from frozen parent")
    return {m["model"]:nano11_gate.recount(cases,m,regrade=name!="expanded") for m in arms}


def run(name,pin):
    cases = PACKETS[name]()
    path = output(name)
    if path.exists():
        raise FileExistsError(path)
    arms = raw(name,cases,pin,True)
    controls_saved = controls_for(name,cases)
    for arm in arms:
        nano12.grades(cases,arm,name=="expanded")
    report = dict(**base.protocol(cases),suite=name,models=[*controls_saved,*arms])
    counts = check(name,cases,report,pin)
    base.save(path,report)
    print(name,counts,digest(path),flush=True)


def familiar(record,pin):
    if record["weights"]!=pin["package"]["weights"] or set(record["counts"])!=set(worker.KEYS):
        raise ValueError("Missing familiar policy or wrong weights")
    expected = dict(original=1024,**dict.fromkeys(REHEARSE,128))
    totals = {}
    for key,counts in record["counts"].items():
        if set(counts)!=set(expected):
            raise ValueError("Missing familiar split")
        total = Counter()
        for kind,size in expected.items():
            row = counts[kind]
            if (set(row) not in ({"total"},{"total","new_actions","changed","wins","losses"})
                    or row["total"]!=size or any(type(n) is not int or n<0 for n in row.values())
                    or not row.get("wins",0)+row.get("losses",0)<=row.get("changed",0)<=row.get("new_actions",0)<=size):
                raise ValueError("Invalid retention record")
            total.update(row)
        totals[key] = dict(total,losses=total["losses"])
    return totals


def assess():
    pin = worker.checked()
    pins = json.loads(RESULTS.read_text())
    if set(pins)!=set(PACKETS)|{"familiar"}:
        raise ValueError("Missing evaluation")
    dev = familiar(json.loads(public_worker.verified(FAMILIAR,pins["familiar"])),pin)
    results = {}
    totals = {k:Counter() for k in worker.KEYS}
    for name,packet in PACKETS.items():
        cases = packet()
        report = json.loads(public_worker.verified(output(name),pins[name]))
        arms = report["models"]
        item = results[name] = dict(total=len(cases),counts=check(name,cases,report,pin))
        if name=="blind16":
            if Counter(c["suite"] for c in cases)!=dict.fromkeys(blind16.SUITES,40):
                raise ValueError("Missing transfer category")
            pairs = {a["model"]:nano13.pairs(a["cases"]) for a in arms}
            item["pairs"] = {k:sum(r["passed"] for r in v) for k,v in pairs.items()}
            item["scores"] = {a["model"]:a["scores"] for a in arms}
        for arm in arms[-2:]:
            key = arm["model"]
            diffs = item[key] = {"vs"+v:nano15.changes(m["cases"],arm["cases"])
                                 for m,v in zip(arms[-5:-2],("13","14","15"),strict=True)}
            if name=="blind16":
                diffs["pairs"] = nano11_gate.paired(pairs[arms[-3]["model"]],pairs[key])
            else:
                union = [any(r["passed"] for r in triple) for triple in
                         zip(*(m["cases"] for m in arms[-5:-2]),strict=True)]
                retained = sum(a and b["passed"] for a,b in zip(union,arm["cases"],strict=True))
                cohort = "blind15" if name=="blind15" else "earlier"
                totals[key][cohort+"_union"]+=sum(union)
                totals[key][cohort+"_retained"]+=retained
                totals[key].update(total=len(cases),correct=arm["passed"],union=sum(union),retained=retained,
                    **{"lost"+v:diffs["vs"+v]["losses"] for v in ("13","14","15")})
        item["adaptive_vs_fixed"] = nano15.changes(arms[-2]["cases"],arms[-1]["cases"])
    for key,t in totals.items():
        fresh = results["blind16"][key]
        if (t["total"],t["earlier_union"],t["blind15_union"])!=(1686,188,37):
            raise ValueError("Incomplete history")
        lost = t["lost13"]+t["lost15"]+dev[key]["losses"]+fresh["vs13"]["losses"]
        ok = nano15.eligible(fresh["vs15"],fresh["pairs"],lost)
        t["eligible"] = ok
        t["plan_scale"] = (ok and t["earlier_retained"]==188 and results["blind16"]["counts"][key]>=72
                           and results["blind14"]["counts"][key]>=120 and results["expanded"]["counts"][key]>=7)
        # The original runner additionally required the full newer union.
        t["scale"] = t["plan_scale"] and t["retained"]==225
    return dict(familiar=dev,historical=totals,results=results)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite",choices=(*PACKETS,"assess","all"))
    name = parser.parse_args().suite
    if name=="assess":
        print(json.dumps(assess(),indent=2))
    else:
        pin = worker.checked()
        for suite in (PACKETS if name=="all" else [name]):
            if name!="all" or not output(suite).exists():
                run(suite,pin)
