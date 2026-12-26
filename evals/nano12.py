"""Compare one fixed raw Nano 1.2 snapshot against five controls and recount retention."""
import argparse
import json
import subprocess
import sys

from axiom_models import pinned_snapshot
from evals import blind12, nano11_gate, nano_lab, public, public_transfer, public_worker
from evals import nano12_controls as controls, nano12_worker as worker

PACKETS = {"blind12":blind12.cases, **nano_lab.PACKETS}
CONTROL_SHA = "731071ca652946ef9bb3f121b03dcedbf968583dd0152cdedbc13ef5d8ee837b"
GROUND_SHA = "4a69850327c9c78e37676ce5731904a7a1f5e7901934414c34b9e2f47de5af4e"


def grades(cases,arm,expanded):
    scores = dict.fromkeys((c["suite"] for c in cases),0)
    for case,row in zip(cases,arm["cases"],strict=True):
        if row["id"]!=case["id"] or not isinstance(row["answer"],str):
            raise ValueError("Unexpected completion")
        grader = public.SUITES[case["suite"]] if expanded else public_transfer
        passed = grader.grade(case,row["answer"])
        row.update(passed=passed,suite=case["suite"],prompt_sha256=public.digest(case["prompt"]))
        scores[case["suite"]]+=int(passed)
    arm.update(passed=sum(scores.values()),scores=scores)


def historical(which,cases):
    if which=="blind12":
        saved = json.loads(public_worker.verified(controls.CONTROL,CONTROL_SHA))
        for k,v in controls.protocol(cases).items():
            if saved[k]!=v:
                raise ValueError("Mismatched fresh controls")
        for arm in saved["models"]:
            grades(cases,arm,False)
        return saved["models"], CONTROL_SHA
    if which=="grounding":
        saved = json.loads(public_worker.verified(public.CACHE/"grounding-grounding.json",GROUND_SHA))
        if saved["protocol"]!="axiom-grounding-v1" or saved["packet_sha256"]!=public.digest(controls.prompts(cases)):
            raise ValueError("Wrong earlier grounding packet")
        return saved["models"][:5], GROUND_SHA
    report = public.compare(cases,nano11=nano_lab.PARENT_SHA,check_only=True,**{which:True})
    public.restore_baselines(report,parent=nano_lab.PARENT_SHA,pins=nano_lab.PINS)
    return report["models"],report["reused"]["sha256"]


def check(which,cases,report):
    meta = worker.checked()
    expected = dict(**controls.protocol(cases),suite=which)
    if any(report[k]!=v for k,v in expected.items()):
        raise ValueError("Changed task packet or budget")
    arms = report["models"]
    if tuple(m["model"] for m in arms)!=(*controls.MODELS,worker.KEY):
        raise ValueError("Expected six raw models in order")
    baselines,sha = historical(which,cases)
    if report["controls"]!=sha or arms[:-1]!=baselines:
        raise ValueError("Changed control results")
    if arms[-1]["provenance"]!=meta or arms[-1]["parent_tensors"]!=80:
        raise ValueError("Candidate differs from frozen model")
    weights = {k:v[1] for k,v in public_worker.CHECKPOINTS.items()}
    weights.update(controls.WEIGHTS)
    counts = {}
    for arm in arms:
        name = arm["model"]
        if name in weights and arm["provenance"]["weights"]!=weights[name]:
            raise ValueError("Wrong checkpoint")
        if name=="qwen35-4b" and arm["provenance"]["revision"]!=pinned_snapshot(name)[0]:
            raise ValueError("Wrong Qwen revision")
        counts[name] = nano11_gate.recount(cases,arm,regrade=which!="expanded")
    return counts


def output(which):
    return public.CACHE/f"nano12-{which}.json"


def raw(which,cases):
    """Persist the first completed inference even if downstream grading fails."""
    pin = worker.checked()
    packet = controls.protocol(cases)
    path = output(which).with_suffix(".raw.json")
    if not path.exists():
        child = subprocess.run([sys.executable,"-IB",worker.__file__],text=True,
                               input=json.dumps(controls.prompts(cases)),stdout=subprocess.PIPE,
                               timeout=max(1200,20*len(cases)),check=True)
        controls.save(path,dict(packet=packet,candidate=json.loads(child.stdout)))
    snapshot = json.loads(path.read_text())
    candidate = snapshot["candidate"]
    if (snapshot["packet"]!=packet or candidate["model"]!=worker.KEY
            or candidate["provenance"]!=pin or candidate["parent_tensors"]!=80
            or [r["id"] for r in candidate["cases"]]!=[c["id"] for c in cases]):
        raise ValueError("First inference differs from the frozen run")
    return candidate


def run(which):
    if output(which).exists():
        raise FileExistsError(output(which))
    cases = PACKETS[which]()
    baselines,sha = historical(which,cases)
    print("Running",which,len(cases),flush=True)
    candidate = raw(which,cases)
    grades(cases,candidate,which=="expanded")
    report = dict(**controls.protocol(cases),suite=which,controls=sha,models=[*baselines,candidate])
    counts = check(which,cases,report)
    controls.save(output(which),report)
    print(which,counts,flush=True)


def pairs(rows):
    return [x["passed"] and y["passed"] for x,y in zip(rows[::2],rows[1::2],strict=True)]


def eligible(fresh,pair_gain,regressions):
    return fresh>=8 and pair_gain>=4 and regressions==0


def assess():
    results = {}
    lost = 0
    for which,packet in PACKETS.items():
        cases = packet()
        report = json.loads(output(which).read_text())
        counts = check(which,cases,report)
        parent,new = report["models"][-2:]
        changes = nano11_gate.paired(parent["cases"],new["cases"])
        results[which] = dict(counts=counts,wins=changes["wins"],losses=changes["losses"])
        if which=="blind12":
            fresh = new["passed"]-parent["passed"]
            complete = {m["model"]:sum(pairs(m["cases"])) for m in report["models"]}
            results[which]["pairs"] = complete
            pair_gain = complete[worker.KEY]-complete[public_worker.NANO11]
        else:
            lost += changes["losses"]
    return dict(results=results,regressions=lost,eligible=eligible(fresh,pair_gain,lost))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite",choices=(*PACKETS,"assess"))
    arg = parser.parse_args().suite
    if arg=="assess":
        print(json.dumps(assess(),indent=2))
    else:
        run(arg)
