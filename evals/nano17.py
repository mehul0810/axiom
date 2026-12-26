"""Recount both Nano 1.7 policies, preserving all original first answers."""
import argparse
from collections import Counter
import json
from pathlib import Path

from axiom_models import pinned_snapshot
from evals import blind17,nano11_gate,nano12,nano13,nano15,nano16,nano16_worker,public,public_worker
from evals import nano12_controls as base,nano17_controls as controls,nano17_worker as worker
from model.nano11.sources import digest
from model.nano12.prepare import REHEARSE

PACKETS = {"blind17":blind17.cases,**nano16.PACKETS}
PINS = Path(__file__).with_name("nano17_pins.json")
RESULTS = PINS.with_name("nano17_results.json")
FAMILIAR = PINS.with_name("nano17_familiar.json")


def output(name):
    return public.CACHE/f"nano17-{name}.json"


def controls_for(name,cases):
    if name!="blind17":
        pins = json.loads(nano16.RESULTS.read_text())
        report = json.loads(public_worker.verified(nano16.output(name),pins[name]))
        nano16.check(name,cases,report,nano16_worker.checked())
        return report["models"][:-1]
    return load_controls(cases,json.loads(PINS.read_text()),controls.DIRECTORY)


def load_controls(cases,pins,directory):
    if set(pins)!=set(controls.MODELS):
        raise ValueError("Incomplete controls")
    weights = {k:v[1] for k,v in public_worker.CHECKPOINTS.items()}
    weights.update(base.WEIGHTS)
    models = []
    for key in controls.MODELS:
        path = directory/f"{key}.json"
        saved = json.loads(public_worker.verified(path,pins[key]))
        arm = saved["run"]
        info = arm["provenance"]
        if saved["packet"]!=base.protocol(cases) or arm["model"]!=key:
            raise ValueError("Different control packet or model")
        if key in weights and info["weights"]!=weights[key]:
            raise ValueError("Unexpected raw control")
        if key=="qwen35-4b" and info["revision"]!=pinned_snapshot(key)[0]:
            raise ValueError("Unexpected Qwen comparison")
        if key==nano16_worker.KEYS[0]:
            if info!=nano16_worker.checked() or arm["mode"]!="fixed" or arm["mlx"]!=info["mlx"]:
                raise ValueError("Unexpected 1.6 control")
        elif key in controls.WORKERS and (info!=controls.WORKERS[key].checked()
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


def familiar(record,pin,keys=worker.KEYS):
    if record["weights"]!=pin["package"]["weights"] or set(record["counts"])!=set(keys):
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
        if name=="blind17":
            if Counter(c["suite"] for c in cases)!=dict.fromkeys(blind17.SUITES,40):
                raise ValueError("Missing transfer category")
            pairs = {a["model"]:nano13.pairs(a["cases"]) for a in arms}
            item["pairs"] = {k:sum(r["passed"] for r in v) for k,v in pairs.items()}
            item["scores"] = {a["model"]:a["scores"] for a in arms}
            item["adaptive_pairs"] = nano11_gate.paired(*(pairs[k] for k in worker.KEYS))
        union = [any(r["passed"] for r in rows)
                 for rows in zip(*(a["cases"] for a in arms[-6:-2]),strict=True)]
        for arm in arms[-2:]:
            key = arm["model"]
            diffs = item[key] = {"vs"+v:nano15.changes(m["cases"],arm["cases"])
                                 for m,v in zip(arms[-6:-2],("13","14","15","16"),strict=True)}
            diffs.update(actions=sum(r["action"] for r in arm["cases"]),
                         correct_actions=sum(r["action"] and r["passed"] for r in arm["cases"]))
            if name=="blind17":
                diffs["pairs"] = nano11_gate.paired(pairs[arms[-3]["model"]],pairs[key])
            else:
                retained = sum(a and b["passed"] for a,b in zip(union,arm["cases"],strict=True))
                totals[key].update(total=len(cases),correct=arm["passed"],union=sum(union),
                                   retained=retained,wins=diffs["vs16"]["wins"],losses=diffs["vs16"]["losses"])
        item["adaptive_vs_fixed"] = nano15.changes(arms[-2]["cases"],arms[-1]["cases"])
    for key,t in totals.items():
        fresh = results["blind17"][key]
        if t["total"]!=1926:
            raise ValueError("Incomplete history")
        t["eligible"] = nano15.eligible(fresh["vs16"],fresh["pairs"],t["losses"]+dev[key]["losses"])
        t["scale"] = (t["eligible"] and t["retained"]==t["union"] and results["blind17"]["counts"][key]>=48
                      and results["blind14"]["counts"][key]>=120 and results["expanded"]["counts"][key]>=7)
    paired = results["blind17"]["adaptive_pairs"]
    return dict(familiar=dev,historical=totals,results=results,
                rsi_gain=paired["p"]<.05 and paired["wins"]>paired["losses"])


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
