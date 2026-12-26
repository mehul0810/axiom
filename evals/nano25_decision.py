"""Tie each conclusion to both first records. Recount fresh paired scores without executing code."""
import argparse
import json
from pathlib import Path

from evals import nano25 as trial, nano25_raw as raw, public_worker
from evals.nano12_controls import save
from evals.nano25_collect import FRESH,KEY,RAW
from evals.nano25_parent import BASE,KEEP,OLD
from model.nano11.sources import digest
from model.nano25 import runtime,train

PIN = Path(__file__).with_suffix(".json")


def decide(report,standalone):
    history = report["history"]
    if (history["total"]!=5869 or set(report["fresh"])!=set(FRESH) or
            any(report["fresh"][k]["total"]!=40 for k in FRESH)
            or standalone["retention"]["selected"]["total"]!=2176):
        raise ValueError("Incomplete test")
    criteria = trial.criteria(history,*(report["fresh"][k] for k in FRESH))
    if criteria!=report["criteria"]:
        raise ValueError("Changed criteria")
    criteria["raw_retention"] = standalone["retention"]["selected"]["losses"]==0
    criteria["raw_public"] = standalone["public"][RAW]>=standalone["public"][OLD]
    def eligible(prefix):
        return all(ok for k,ok in criteria.items() if k.startswith(prefix))
    if eligible("integrated_")!=report["integrated_pass"]:
        raise ValueError("Inconsistent integrated decision")
    return dict(criteria=criteria,integrated_pass=eligible("integrated_"),raw_pass=eligible("raw_"))


def evidence():
    paths = (Path(__file__),trial.REPORT,trial.collect.PINS,raw.REPORT,raw.PINS,train.PIN,runtime.PIN)
    return {p.name:digest(p) for p in paths}


def verify(seal=False):
    stamp = evidence()
    report = json.loads(trial.REPORT.read_text())
    standalone = json.loads(raw.REPORT.read_text())
    if (report["first"]!=digest(trial.collect.PINS) or standalone["first"]!=digest(raw.PINS)
            or digest(raw.VERDICTS)!=standalone["verdicts"]):
        raise ValueError("Wrong grade records")
    raw.check_pins(standalone["first"])
    fit = train.verify()
    if fit["weights"]!=json.loads(raw.PINS.read_text())["identity"]["weights"]["selected"]:
        raise ValueError("Different selected weights")
    groups,record,rows,_ = trial.collect.read()
    verdicts = json.loads(public_worker.verified(trial.VERDICTS,report["verdicts"]))
    actions = record["actions"]
    arms = trial.joined(groups,actions,rows)
    for k in FRESH:
        if trial.fresh_score(k,groups[k],arms[k],actions[k],verdicts["code"])!=report["fresh"][k]:
            raise ValueError("Changed fresh decisions")
    if verdicts["code"]:
        raise ValueError("Unmatched fresh grades")

    # Paired reading observations share a passage. Use the passage as the
    # unit of comparison for this descriptive exact sign test.
    name = FRESH[1]
    cases = groups[name]
    def paired(rows):
        scored = trial.grades.fresh_score(name,cases,KEY,rows,{})["cases"]
        return trial.grades.nano19.paired_cases(scored)
    previous = arms[name][KEEP]
    current = [dict(id=c["id"],**r["after"]) if "after" in r else b
               for c,r,b in zip(cases,actions[name],previous,strict=True)]
    paired_changes = {k:trial.grades.gate.paired(paired(arms[name][k]),paired(current))
                      for k in (BASE,KEEP)}
    result = dict(files=stamp,reading_pairs=paired_changes,**decide(report,standalone))
    if stamp!=evidence():
        raise ValueError("Evidence changed")
    if seal:
        save(PIN,result)
    if json.loads(PIN.read_text())!=result:
        raise ValueError("Decision changed")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal",action="store_true")
    print(json.dumps(verify(parser.parse_args().seal),indent=2))
