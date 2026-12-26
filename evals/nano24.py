"""Verify first-test decisions, prior skills and separate raw public results."""
import argparse
import json
from pathlib import Path

from evals import nano24_collect as collect, nano24_grades as grades, nano24_raw as raw
from evals import nano24_retention as retention, public_worker, unseen22
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano24 import runtime,select,train

REPORT = Path(__file__).with_name("nano24_decision.json")
BASE,KEY,QWEN = grades.BASE,grades.KEY,grades.QWEN


def decision(results,prior,diagnostic):
    if ({k:results[k]["total"] for k in grades.SIZES}!=grades.SIZES
            or prior["total"]!=sum(retention.SIZES.values())):
        raise ValueError("Incomplete comparison")
    historical = [results[k] for k in grades.SIZES if k not in grades.FRESH]
    history = dict(total=sum(r["total"] for r in historical)+prior["total"])
    for key in ("gains","losses"):
        history[key] = prior[key]+sum(r["vs_parent"][key] for r in historical)
    public = {k:sum(results[name]["counts"][k] for name in raw.SIZES) for k in (BASE,KEY,QWEN)}
    losses = sum(row["losses"] for row in prior["raw"].values())
    reading,broad = results["reading"],results["broad"]
    criteria = dict(
        raw_retention=losses==0,
        integrated_retention=history["losses"]==0 and prior["pending"]==0,
    )
    for name,current,old in (("raw",grades.RAW,grades.OLD_RAW),("integrated",KEY,BASE)):
        criteria[name+"_reading"] = reading["counts"][current]>reading["counts"][old]
        criteria[name+"_pairs"] = reading["complete"][current]>reading["complete"][old]
        criteria[name+"_broad"] = (broad["counts"][current]>=broad["counts"][old]
                                   and broad["complete"][current]>=broad["complete"][old])
    return dict(public=public,raw_public=diagnostic["public"],earlier=history,raw_losses=losses,
                criteria=criteria,eligible_for_confirmation=all(criteria.values()))


def coverage():
    pins = json.loads(collect.PINS.read_text())
    saved = json.loads(public_worker.verified(collect.FILES[KEY],pins["arms"][KEY]))
    groups = collect.packets()
    decisions = collect.validate(groups,saved["run"],KEY)
    result = {}
    proposals = iter(saved["run"]["proposals"])
    for name,cases in groups.items():
        answers = [next(proposals) for c in cases]
        result[name] = dict(total=len(cases),proposed=sum(v is not None for v in answers),
                            accepted=sum(row["route"]=="span" for row in decisions[name]))
        if name in grades.FRESH:
            result[name]["correct_instruction_proposals"] = sum(
                unseen22.grade(c,a) for c,a in zip(cases,answers,strict=True)
                if c["suite"]=="instruction" and a is not None)
    return result


def evidence():
    paths = (Path(__file__),train.PIN,select.PIN,runtime.PIN,collect.PINS,grades.GRADES,grades.REPORT,
             retention.PINS,retention.REPORT,raw.PINS,raw.REPORT)
    return {p.name:digest(p) for p in paths}


def verify(seal=False):
    files = evidence()
    select.verify()
    runtime.verify()
    record = grades.assess()
    if record!=json.loads(grades.REPORT.read_text()):
        raise ValueError("Changed transfer scores")
    result = dict(files=files,coverage=coverage(),**decision(record,retention.read(),raw.assess()))
    if files!=evidence():
        raise ValueError("Changed evidence")
    if seal:
        save(REPORT,result)
    if result!=json.loads(REPORT.read_text()):
        raise ValueError("Changed decision")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal",action="store_true")
    print(json.dumps(verify(parser.parse_args().seal),indent=2))
