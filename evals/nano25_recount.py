"""Repeat the frozen 2.5 comparison using the on-disk shape of historical loss IDs.

The original scorer is part of the first-answer identity. Its Python pairs
become JSON arrays. Validate those pairs explicitly before comparing every
saved field, without editing the scorer, its pins or its original report.
"""
import json

from evals import nano25 as trial, nano25_decision as decision, public_worker
from model.nano11.sources import digest


def verify_history(history,saved):
    lost = history["lost_ids"]
    if len(lost)!=history["losses"] or any(
            not isinstance(r,tuple) or len(r)!=2 or not all(isinstance(x,str) for x in r)
            for r in lost):
        raise ValueError("Invalid loss record")
    restored = dict(history,lost_ids=[list(pair) for pair in lost])
    if restored!=saved:
        raise ValueError("Historical comparison changed")


def recount():
    fingerprint = decision.evidence()
    checks = decision.verify()
    report = json.loads(trial.REPORT.read_text())
    groups,record,rows,items = trial.collect.read()
    actions = record["actions"]
    runs = trial.joined(groups,actions,rows)
    entries = list(trial.submissions(groups,runs))
    verdicts = json.loads(public_worker.verified(trial.VERDICTS,report["verdicts"]))
    if (len(entries)!=report["sandbox"] or len(entries)!=120
            or {k for k,_,_ in entries}!=set(verdicts["code"])
            or len(verdicts["code"])!=120 or any(type(v) is not bool for v in verdicts["code"].values())):
        raise ValueError("Incorrect submissions or grades")
    reviews = json.loads(public_worker.verified(trial.collect.RATINGS,report["ratings"])) if items else []
    blind = trial.retention.blind_grades(items,record["order"],reviews)
    fresh = {k:trial.fresh_score(k,groups[k],runs[k],actions[k],verdicts["code"]) for k in trial.FRESH}
    history = trial.regression(groups,actions,verdicts["earlier"],blind)
    verify_history(history,report["history"])
    result = dict(first=digest(trial.collect.PINS),ratings=digest(trial.collect.RATINGS) if items else None,
                  verdicts=digest(trial.VERDICTS),sandbox=len(entries),history=report["history"],
                  fresh=fresh,criteria=trial.criteria(history,*fresh.values()),
                  integrated_pass=checks["integrated_pass"])
    if verdicts["code"] or result!=report or decision.evidence()!=fingerprint:
        raise ValueError("Unreproducible first comparison")
    return result


if __name__=="__main__":
    result = recount()
    print(result["history"]["public"],result["criteria"])
