"""Matched comparison of the two supervised updates against five raw controls."""
import argparse
import json
import os

from evals import blind11, grounding_cases, public, public_transfer, public_worker
from model.nano_lab.measure import exports
from model.nano_lab.engine import PARENT_SHA

PINS = {
    "axiom-public-expanded-v1": ("nano11-expanded.json",
        "ad4371f06ec1839b85f8bad63e558b7103ed754326cd23222b273bde1362097b"),
    "axiom-nano-transfer-v1": ("nano11-transfer.json",
        "716a1fad9cabb03f7ebd02166748bc21ae2e748030275f4aacb38984d44c7862"),
    "axiom-nano-blind11-v1": ("nano11-blind.json",
        "06d3a361e499bb7aacc42ec56a9f92e114a89427a206bea90a2b1f2c2395944c"),
}


def pairs(rows):
    if [r['id'] for r in rows]!=[c['id'] for c in grounding_cases.cases()]:
        raise ValueError("Wrong pair order")
    return sum(a["passed"] and b["passed"] for a,b in zip(rows[::2],rows[1::2],strict=True))


def run(which, fresh=False):
    options = {"grounding":grounding_cases.cases, "transfer":public_transfer.cases,
               "expanded":lambda:public.packet(public.CACHE,expanded=True),
               "blind11":blind11.cases}
    rows = options[which]()
    path = public.CACHE/f"grounding-{which}.json"
    if path.exists():
        raise FileExistsError(path)
    pins = None if fresh or which=="grounding" else PINS
    study = dict(zip(public_worker.LAB,(meta["sha256"] for meta in exports()),strict=True))
    report = public.compare(rows,nano11=PARENT_SHA,study=study,pins=pins,**{which:True})
    for arm in report["models"]:
        if which=="grounding":
            arm["pairs"] = pairs(arm["cases"])
        print(arm["model"],arm["passed"],arm["scores"],arm.get("pairs",""),flush=True)
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w") as f:
        json.dump(report,f,indent=2)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite",choices=("grounding","transfer","expanded","blind11"))
    parser.add_argument("--fresh",action="store_true",help="Rerun historical controls on regression packets")
    args = parser.parse_args()
    run(args.suite,args.fresh)
