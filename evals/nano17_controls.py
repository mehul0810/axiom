"""Collect ten ungraded Nano 1.7 controls, preserving each completed run."""
import json

from evals import blind17, public, nano16_worker
from evals import nano12_controls as base, nano12_worker, nano13_worker, nano14_worker, nano15_worker
from evals.nano13_controls import infer

WORKERS = {w.KEY:w for w in (nano12_worker,nano13_worker,nano14_worker,nano15_worker)}
WORKERS[nano16_worker.KEYS[0]] = nano16_worker
MODELS = (*base.MODELS,*WORKERS)
DIRECTORY = public.CACHE/"controls17"


def collect(cases=None,directory=DIRECTORY):
    if cases is None:
        cases = blind17.cases()
    packet = base.protocol(cases)
    directory.mkdir(mode=0o700,exist_ok=True)
    for name in MODELS:
        path = directory/f"{name}.json"
        if not path.exists():
            print("Collecting",name,flush=True)
            arm = (infer(WORKERS[name],cases) if name in WORKERS
                   else public.infer(name,base.prompts(cases),base.WEIGHTS.get(name)))
            if name==nano16_worker.KEYS[0]:
                arm = arm[0]
            base.save(path,dict(packet=packet,run=arm))
        record = json.loads(path.read_text())
        arm = record["run"]
        if (record["packet"]!=packet or arm["model"]!=name
                or [c["id"] for c in arm["cases"]]!=[c["id"] for c in cases]
                or (name in WORKERS and arm["provenance"]!=WORKERS[name].checked())):
            raise ValueError("Control or prompt mismatch")


if __name__=="__main__":
    collect()
