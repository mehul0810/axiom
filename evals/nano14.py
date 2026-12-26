"""Compare the frozen Nano 1.4 export with seven raw controls and apply PLAN.md."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

SRC = str(Path(__file__).resolve().parents[1]/"src")
if SRC not in sys.path:
    sys.path.insert(0,SRC)

from axiom_models import pinned_snapshot
from evals import blind14, nano11_gate, nano12, nano13, public, public_worker
from evals import nano12_controls as base, nano12_worker, nano13_worker
from evals import nano14_controls as controls, nano14_worker as worker
from model.nano11.sources import digest

PACKETS = {"blind14":blind14.cases, **nano13.PACKETS}
PINS = Path(__file__).with_name("nano14_pins.json")
RESULTS = Path(__file__).with_name("nano14_results.json")
TARGETS = ("blind14-math","blind14-reason","blind14-output")
PARENTS = {nano12_worker.KEY:80, nano13_worker.KEY:111, worker.KEY:worker.runtime.PARENT_TENSORS}


def baselines(which,cases):
    if which!="blind14":
        pins = json.loads(nano13.RESULTS.read_text())
        report = json.loads(public_worker.verified(nano13.output(which),pins[which]))
        nano13.check(which,cases,report)
        return report["models"]

    pins = json.loads(PINS.read_text())
    if set(pins)!=set(controls.MODELS):
        raise ValueError("Expected seven frozen controls")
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
    return public.CACHE/f"nano14-{which}.json"


def raw(which,cases,*,collect=False):
    """Resume grading from the first saved inference, even after a grading failure."""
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
    # Expanded public code is graded only once. Bind each grade to its original output.
    first = raw(which,cases)
    graded = arms[-1]
    for a,b in zip(first["cases"],graded["cases"],strict=True):
        if b!={**a,**{k:b[k] for k in ("suite","passed","prompt_sha256")}}:
            raise ValueError("Changed first response")
    if graded!={**first,**{k:graded[k] for k in ("cases","scores","passed")}}:
        raise ValueError("Changed model identity")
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


def eligible(fresh,complete,expanded,gains,changes,regressions):
    return (regressions==0 and fresh>=120 and complete>=50 and expanded>=7
            and sum(gains[key]>0 for key in TARGETS)>=2
            and changes["wins"]>changes["losses"] and changes["p"]<.05)


def assess():
    pins = json.loads(RESULTS.read_text())
    if set(pins)!=set(PACKETS):
        raise ValueError("Incomplete report pins")
    results = {}
    previous = correct = lost = 0
    for which,packet in PACKETS.items():
        cases = packet()
        report = json.loads(public_worker.verified(output(which),pins[which]))
        counts = check(which,cases,report)
        old,new = report["models"][-2:]
        before,after = old["cases"],new["cases"]
        delta = nano11_gate.paired(before,after)
        item = results[which] = dict(total=len(cases),counts=counts,
                                     wins=delta["wins"],losses=delta["losses"])
        item["lost_ids"] = [a["id"] for a,b in zip(before,after,strict=True)
                            if a["passed"] and not b["passed"]]
        item["unchanged_correct"] = sum(a["passed"] and b["passed"] and a["answer"]==b["answer"]
                                        for a,b in zip(before,after,strict=True))
        if which=="blind14":
            if Counter(c["suite"] for c in cases)!=dict.fromkeys(blind14.SUITES,50):
                raise ValueError("Incomplete fresh evaluation")
            changes = nano11_gate.paired(nano13.pairs(before),nano13.pairs(after))
            item["pairs"] = {m["model"]:sum(p["passed"] for p in nano13.pairs(m["cases"]))
                             for m in report["models"]}
            item["scores"] = {m["model"]:m["scores"] for m in report["models"]}
            item["gains"] = {key:new["scores"][key]-old["scores"][key] for key in blind14.SUITES}
        else:
            previous += len(cases)
            correct += counts[nano13_worker.KEY]
            lost += delta["losses"]
    if previous!=1046 or correct!=77 or results["expanded"]["total"]!=70:
        raise ValueError("Incomplete historical evaluation")
    fresh = results["blind14"]
    regressions = lost+fresh["losses"]
    passed = eligible(fresh["counts"][worker.KEY],fresh["pairs"][worker.KEY],
                      results["expanded"]["counts"][worker.KEY],fresh["gains"],changes,regressions)
    return dict(results=results,historical_total=previous,historical_correct=correct,historical_regressions=lost,
                fresh_regressions=fresh["losses"],regressions=regressions,
                pair_changes=changes,eligible=passed)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite",choices=(*PACKETS,"assess"))
    arg = parser.parse_args().suite
    if arg=="assess":
        print(json.dumps(assess(),indent=2))
    else:
        run(arg)
