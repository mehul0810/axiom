"""Matched comparison of the two supervised updates against five raw controls."""
import argparse
import json
import os

from axiom_models import pinned_snapshot
from evals import blind11, grounding_cases, nano11_gate, public, public_transfer, public_worker
from model.nano_lab.measure import exports, paired
from model.nano_lab.engine import PARENT_SHA

PINS = {
    "axiom-public-expanded-v1": ("nano11-expanded.json",
        "ad4371f06ec1839b85f8bad63e558b7103ed754326cd23222b273bde1362097b"),
    "axiom-nano-transfer-v1": ("nano11-transfer.json",
        "716a1fad9cabb03f7ebd02166748bc21ae2e748030275f4aacb38984d44c7862"),
    "axiom-nano-blind11-v1": ("nano11-blind.json",
        "06d3a361e499bb7aacc42ec56a9f92e114a89427a206bea90a2b1f2c2395944c"),
}
PACKETS = {"grounding":grounding_cases.cases, "transfer":public_transfer.cases,
           "expanded":lambda:public.packet(public.CACHE,expanded=True), "blind11":blind11.cases}


def pairs(rows):
    if [r['id'] for r in rows]!=[c['id'] for c in grounding_cases.cases()]:
        raise ValueError("Wrong pair order")
    return sum(a["passed"] and b["passed"] for a,b in zip(rows[::2],rows[1::2],strict=True))


def weights(metas):
    return dict(zip(public_worker.LAB,(meta["sha256"] for meta in metas),strict=True))


def eligible(speedup, dense, projected):
    """This gate applies only to the supervised optimization, never to model promotion."""
    return (speedup>1 and projected["passed"]>=dense["passed"]-2
            and projected["pairs"]>=dense["pairs"]-2)


def check(which, rows, report, study):
    pins = PINS if "reused" in report else None
    expected = public.compare(rows,nano11=PARENT_SHA,study=study,pins=pins,
                              check_only=True,**{which:True})
    for k,v in expected.items():
        if k=="models":
            if report[k][:len(v)]!=v:
                raise ValueError("Changed historical results")
        elif report[k]!=v:
            raise ValueError(f"Unmatched report field: {k}")
    baselines = {m:v[1] for m,v in public_worker.CHECKPOINTS.items()}
    baselines.update({public_worker.NANO:public_worker.NANO10_SHA256,
                      public_worker.NANO11:PARENT_SHA, **study})
    order = (*public_worker.MODELS,public_worker.NANO,public_worker.NANO11,*public_worker.LAB)
    if tuple(m["model"] for m in report["models"])!=order:
        raise ValueError("Incomplete model comparison")
    counts = {}
    for arm in report["models"]:
        name = arm["model"]
        if name in baselines and arm["provenance"]["weights"]!=baselines[name]:
            raise ValueError("Wrong model weights")
        if name=="qwen35-4b" and arm["provenance"].get("revision")!=pinned_snapshot(name)[0]:
            raise ValueError("Wrong external reference revision")
        counts[name] = nano11_gate.recount(rows,arm,regrade=which!="expanded")
        if which=="grounding" and arm["pairs"]!=pairs(arm["cases"]):
            raise ValueError("Wrong complete pair count")
    return counts


def assess():
    metas = exports()
    timings = paired(*metas)
    counts = {}
    for which,packet in PACKETS.items():
        report = json.loads((public.CACHE/f"grounding-{which}.json").read_text())
        counts[which] = check(which,packet(),report,weights(metas))
        if which=="grounding":
            fresh = report["models"]
    return dict(training=timings,counts=counts,pairs={m["model"]:m["pairs"] for m in fresh},
                use_for_supervised_experiments=eligible(timings["speedup"],*fresh[-2:]))


def run(which, fresh=False):
    rows = PACKETS[which]()
    path = public.CACHE/f"grounding-{which}.json"
    if path.exists():
        raise FileExistsError(path)
    pins = None if fresh or which=="grounding" else PINS
    study = weights(exports())
    report = public.compare(rows,nano11=PARENT_SHA,study=study,pins=pins,**{which:True})
    for arm in report["models"]:
        if which=="grounding":
            arm["pairs"] = pairs(arm["cases"])
        print(arm["model"],arm["passed"],arm["scores"],arm.get("pairs",""),flush=True)
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w") as f:
        json.dump(report,f,indent=2)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite",choices=(*PACKETS,"assess"))
    parser.add_argument("--fresh",action="store_true",help="Rerun historical controls on regression packets")
    args = parser.parse_args()
    if args.suite=="assess":
        print(json.dumps(assess(),indent=2))
    else:
        run(args.suite,args.fresh)
