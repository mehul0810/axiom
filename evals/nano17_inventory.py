"""Separate, previously seen 48-question inventory diagnostic."""
import json
from pathlib import Path

from evals import nano11_gate,nano12,nano13,nano16_worker,nano17,public_worker
from evals.nano12_controls import protocol,save
from evals.nano13_controls import infer
from model.nano11.sources import digest

PACKET = Path(__file__).with_name("nano16_inventory.json")
PIN = "ab5f02f4e047f22cc4937fd7812f1f48c2fd8e5cd4259232f6c4adaaed63192a"


def diagnostic():
    rows = json.loads(public_worker.verified(PACKET,PIN))
    if len(rows)!=48:
        raise ValueError("Incomplete inventory")
    path = nano17.output("inventory").with_suffix(".raw.json")
    if not path.exists():
        controls = infer(nano16_worker,rows)
        current = infer(nano17.worker,rows)
        save(path,dict(packet=protocol(rows),arms=[*controls,*current]))
    raw = json.loads(path.read_text())
    if raw["packet"]!=protocol(rows):
        raise ValueError("Different inventory protocol")
    arms = raw["arms"]
    results = {}
    for m,k in zip(arms,(*nano16_worker.KEYS,*nano17.worker.KEYS),strict=True):
        expected = nano16_worker.checked() if k in nano16_worker.KEYS else nano17.worker.checked()
        if m["model"]!=k or m["provenance"]!=expected:
            raise ValueError("Wrong candidate")
        nano12.grades(rows,m,False)
        cases = m["cases"]
        results[k] = dict(correct=nano11_gate.recount(rows,m,regrade=True),
                          actions=sum(r["action"] for r in cases),
                          pairs=sum(r["passed"] for r in nano13.pairs(cases)),
                          delta=nano11_gate.paired(arms[0]["cases"],cases))
    return dict(raw=digest(path),models=results,
                adaptive=nano11_gate.paired(*(nano13.pairs(m["cases"]) for m in arms[-2:])))


if __name__=="__main__":
    print(json.dumps(diagnostic(),sort_keys=True,indent=2))
