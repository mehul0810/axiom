"""Collect the six raw comparisons without grading. Keep completed control runs."""
import json
import subprocess
import sys

from evals import blind13, public
from evals import nano12_controls as base, nano12_worker as parent

MODELS = (*base.MODELS,parent.KEY)
DIRECTORY = public.CACHE/"controls13"


def infer(worker,cases):
    child = subprocess.run([sys.executable,"-IB",worker.__file__],text=True,
                           input=json.dumps(base.prompts(cases)),stdout=subprocess.PIPE,
                           timeout=max(1200,20*len(cases)),check=True)
    return json.loads(child.stdout)


def collect():
    cases = blind13.cases()
    packet = base.protocol(cases)
    DIRECTORY.mkdir(mode=0o700,exist_ok=True)
    for key in MODELS:
        path = DIRECTORY/f"{key}.json"
        if not path.exists():
            print("Collecting",key,flush=True)
            result = (infer(parent,cases) if key==parent.KEY
                      else public.infer(key,base.prompts(cases),base.WEIGHTS.get(key)))
            base.save(path,dict(packet=packet,run=result))
        saved = json.loads(path.read_text())
        run = saved["run"]
        if (saved["packet"]!=packet or run["model"]!=key
                or [r["id"] for r in run["cases"]]!=[r["id"] for r in cases]
                or (key==parent.KEY and run["provenance"]!=parent.checked())):
            raise ValueError("Unexpected control result")


if __name__=="__main__":
    collect()
