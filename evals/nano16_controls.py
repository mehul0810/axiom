"""Collect nine ungraded Nano 1.6 controls, preserving each completed run."""
import json

from evals import blind16, public
from evals import nano12_controls as base, nano12_worker, nano13_worker, nano14_worker, nano15_worker
from evals.nano13_controls import infer

WORKERS = {w.KEY:w for w in (nano12_worker,nano13_worker,nano14_worker,nano15_worker)}
MODELS = (*base.MODELS,*WORKERS)
DIRECTORY = public.CACHE/"controls16"


def collect():
    cases = blind16.cases()
    packet = base.protocol(cases)
    DIRECTORY.mkdir(mode=0o700,exist_ok=True)
    for name in MODELS:
        path = DIRECTORY/f"{name}.json"
        if not path.exists():
            print("Collecting",name,flush=True)
            arm = (infer(WORKERS[name],cases) if name in WORKERS
                   else public.infer(name,base.prompts(cases),base.WEIGHTS.get(name)))
            base.save(path,dict(packet=packet,run=arm))
        record = json.loads(path.read_text())
        arm = record["run"]
        if (record["packet"]!=packet or arm["model"]!=name
                or [c["id"] for c in arm["cases"]]!=[c["id"] for c in cases]
                or (name in WORKERS and arm["provenance"]!=WORKERS[name].checked())):
            raise ValueError("Control or prompt mismatch")


if __name__=="__main__":
    collect()
