"""Post-trial diagnostic only. Never use these answers to choose a policy."""
import json
from pathlib import Path

from evals import nano25_collect as collect, nano25_controls as controls, public_worker
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano25 import extract,runtime

REPORT = Path(__file__).with_suffix(".json")


def diagnostic():
    pin = json.loads(collect.PINS.read_text())
    runtime.verify()
    params = extract.load()
    earlier = controls.read()[controls.worker.KEEP]["cases"][40:]
    cases = controls.packets()["reading"]
    record = json.loads(public_worker.verified(collect.FIRST,pin["first"]))
    actions = record["actions"]["new-reading"]
    choices = [extract.answer(params,c["prompt"]) for c in cases]
    ok = []
    blocked = protected = accepted = 0
    for c,base,action,value in zip(cases,earlier,actions,choices,strict=True):
        if c["id"]!=base["id"] or base["id"]!=action["id"]:
            raise ValueError("Different reading inputs")
        passed = value==c["expected"]
        ok.append(passed)
        if "after" in action:
            if action["after"]["answer"]!=value:
                raise ValueError("Different reader")
            accepted += 1
        elif value:
            earlier_correct = base["answer"].strip()==c["expected"]
            blocked += passed and not earlier_correct
            protected += earlier_correct and not passed
    return dict(source=digest(Path(__file__)),first=digest(collect.PINS),total=len(ok),
                proposed=sum(v is not None for v in choices),correct=sum(ok),
                complete=sum(a and b for a,b in zip(ok[::2],ok[1::2],strict=True)),
                accepted=accepted,correct_changes_blocked=blocked,incorrect_changes_blocked=protected)


if __name__=="__main__":
    result = diagnostic()
    if not REPORT.exists():
        save(REPORT,result)
    if json.loads(REPORT.read_text())!=result:
        raise ValueError("Changed post-trial coverage")
    print(result)
