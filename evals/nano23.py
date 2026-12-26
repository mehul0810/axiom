"""Recount Nano 2.3 without executing submissions or changing the frozen models."""
import argparse
from collections import Counter
import json
from pathlib import Path

from evals import nano23_grades as grades, nano23_retention as retention
from evals import nano23_supplement as supplement, nano23_scope as scope
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano23 import runtime, train, prepare

REPORT = Path(__file__).with_name("nano23_decision.json")
PUBLIC = ("holdout","code","expanded")
BASE, KEY, QWEN = grades.BASE, grades.KEY, grades.QWEN


def decision(results,protected):
    if ({k:results[k]["total"] for k in grades.SIZES}!=grades.SIZES
            or protected["total"]!=sum(retention.SIZES.values())):
        raise ValueError("Incomplete comparison")
    public = {m:sum(results[k]["counts"][m] for k in PUBLIC) for m in (BASE,KEY,QWEN)}
    prior = {k:r for k,r in results.items() if k in grades.SIZES and k!="independent"}
    history = dict(total=sum(r["total"] for r in prior.values())+protected["total"])
    for key in ("gains","losses"):
        history[key] = protected[key]+sum(r["vs_parent"][key] for r in prior.values())
    fresh = results["independent"]
    rules = dict(tasks=fresh["counts"][KEY]>fresh["counts"][BASE],
                 pairs=fresh["complete"][KEY]>fresh["complete"][BASE],
                 preserved=history["losses"]==0)
    for skill in ("instruction","implementation"):
        rules[skill] = fresh["suites"][KEY][skill]>=fresh["suites"][BASE][skill]
    return dict(public=public,earlier=history,criteria=rules,eligible_for_confirmation=all(rules.values()))


def coverage(groups):
    """Measure full parser coverage before any classifier or direct-answer veto."""
    states = json.loads((runtime.FIT/runtime.FILES[1]).read_text())
    return {name:dict(Counter(route for c in packet for route,module in runtime.SPECIALISTS.items()
                              if module.predict(states[route],c["prompt"])))
            for name,packet in groups.items()}


def evidence():
    paths = (Path(__file__),runtime.PIN,grades.REPORT,grades.GRADES,grades.collect.PINS,
             retention.REPORT,retention.PINS,supplement.REPORT,supplement.PINS,scope.REPORT,scope.PINS)
    return {p.name:digest(p) for p in paths}


def verify(*,seal=False):
    files = evidence()
    pin = runtime.verify()
    rows,meta = prepare.read()
    states,metrics = train.fit_decoders(rows)
    if (pin["data"]!=meta or pin["trainer"]!=digest(Path(train.__file__))
            or states!=json.loads((runtime.FIT/runtime.FILES[1]).read_text())
            or metrics!=pin["specialists"]):
        raise ValueError("Cannot reproduce the training evidence")
    record = grades.assess()
    if record!=json.loads(grades.REPORT.read_text()):
        raise ValueError("Changed matched scores")
    protected = retention.read()
    supplement.read()
    scope.read()
    groups = grades.collect.packets()
    groups["daily"] = supplement.everyday.cases()
    result = dict(files=files,proposals=coverage(groups),**decision(record,protected))
    if files!=evidence() or runtime.verify()!=pin:
        raise ValueError("Changed evidence")
    if seal:
        save(REPORT,result)
    if result!=json.loads(REPORT.read_text()):
        raise ValueError("Changed decision")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal",action="store_true",help="create the first verified decision once")
    print(json.dumps(verify(seal=parser.parse_args().seal),indent=2))
