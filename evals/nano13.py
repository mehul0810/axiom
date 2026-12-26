"""Compare a frozen 1.3 export with six controls and audit retention by prompt."""
import argparse
import json
from pathlib import Path

from axiom_models import pinned_snapshot
from evals import blind13, nano11_gate, nano12, public, public_worker
from evals import nano12_controls as base, nano12_worker as parent
from evals import nano13_controls as controls, nano13_worker as worker
from model.nano11.sources import digest

PACKETS = {"blind13":blind13.cases,**nano12.PACKETS}
PINS = json.loads(Path(__file__).with_name("nano13_pins.json").read_text())
RESULTS = Path(__file__).with_name("nano13_results.json")


def prior(path):
    sha = PINS[str(path.relative_to(public.CACHE))]
    return json.loads(public_worker.verified(path,sha))


def baselines(which,cases):
    if which!="blind13":
        report = prior(nano12.output(which))
        nano12.check(which,cases,report)
        return report["models"]
    weights = {k:v[1] for k,v in public_worker.CHECKPOINTS.items()}
    weights.update(base.WEIGHTS)
    arms = []
    for name in controls.MODELS:
        snapshot = prior(controls.DIRECTORY/f"{name}.json")
        arm = snapshot["run"]
        info = arm["provenance"]
        if snapshot["packet"]!=base.protocol(cases) or arm["model"]!=name:
            raise ValueError("Different model or question packet")
        if name in weights and info["weights"]!=weights[name]:
            raise ValueError("Wrong control checkpoint")
        if name=="qwen35-4b" and info["revision"]!=pinned_snapshot(name)[0]:
            raise ValueError("Wrong Qwen revision")
        if name==parent.KEY and (info!=parent.checked() or arm["parent_tensors"]!=80):
            raise ValueError("Unexpected Nano 1.2 control")
        nano12.grades(cases,arm,False)
        arms.append(arm)
    return arms


def output(which):
    return public.CACHE/f"nano13-{which}.json"


def raw(which,cases,*,collect=False):
    """A failed grading run can only resume from the original saved answers."""
    pin = worker.checked()
    path = output(which).with_suffix(".raw.json")
    packet = base.protocol(cases)
    if collect and not path.exists():
        base.save(path,dict(packet=packet,candidate=controls.infer(worker,cases)))
    saved = json.loads(path.read_text())
    arm = saved["candidate"]
    if (saved["packet"]!=packet or arm["model"]!=worker.KEY or arm["provenance"]!=pin
            or arm["parent_tensors"]!=111 or arm["mlx"]!=pin["spec"]["mlx"]
            or [r["id"] for r in arm["cases"]]!=[c["id"] for c in cases]):
        raise ValueError("Changed first inference")
    return arm


def check(which,cases,report):
    arms = report["models"]
    expected = dict(**base.protocol(cases),suite=which)
    if any(report[k]!=v for k,v in expected.items()) or arms[:-1]!=baselines(which,cases):
        raise ValueError("Changed comparison protocol or controls")
    # Verify the graded run against the original responses without executing model code.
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


def pairs(rows):
    result = []
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        if a["suite"]!=b["suite"]:
            raise ValueError("Pair crosses categories")
        result.append(dict(id=(a["id"],b["id"]),suite=a["suite"],passed=a["passed"] and b["passed"]))
    return result


def eligible(cases,complete,lost):
    return (cases["wins"]-cases["losses"]>=16 and complete["wins"]-complete["losses"]>=8
            and complete["improved_categories"]>=2 and complete["p"]<.05 and lost==0)


def assess():
    pins = json.loads(RESULTS.read_text())
    results = {}
    lost = 0
    previous = 0
    for which,packet in PACKETS.items():
        cases = packet()
        report = json.loads(public_worker.verified(output(which),pins[which]))
        counts = check(which,cases,report)
        old,new = [m["cases"] for m in report["models"][-2:]]
        delta = nano11_gate.paired(old,new)
        item = results[which] = dict(counts=counts,wins=delta["wins"],losses=delta["losses"])
        item["lost_ids"] = [a["id"] for a,b in zip(old,new,strict=True)
                            if a["passed"] and not b["passed"]]
        item["unchanged_correct"] = sum(a["passed"] and a["answer"]==b["answer"]
                                        for a,b in zip(old,new,strict=True))
        if which=="blind13":
            fresh = delta
            changed = nano11_gate.paired(pairs(old),pairs(new))
            item["pairs"] = {m["model"]:sum(p["passed"] for p in pairs(m["cases"])) for m in report["models"]}
        else:
            lost += delta["losses"]
            previous += len(cases)
    if previous!=886 or len(blind13.cases())!=160:
        raise ValueError("Incomplete evaluation")
    return dict(results=results,regressions=lost,pair_changes=changed,
                eligible=eligible(fresh,changed,lost))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite",choices=(*PACKETS,"assess"))
    arg = parser.parse_args().suite
    if arg=="assess":
        print(json.dumps(assess(),indent=2))
    else:
        run(arg)
