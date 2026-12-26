"""Collect the five raw controls without grading or revealing model answers."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

from evals import blind12, public, public_worker
from model.nano_lab.engine import PARENT_SHA

WEIGHTS = {public_worker.NANO:public_worker.NANO10_SHA256,public_worker.NANO11:PARENT_SHA}
MODELS = (*public_worker.MODELS,*WEIGHTS)
CONTROL = public.CACHE/"nano12-controls.json"


def save(path,report):
    """Publish a complete private result once, even with competing writers."""
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent) as f:
        json.dump(report,f,indent=2)
        f.flush()
        os.link(f.name,path)


def prompts(cases):
    return [dict(id=r["id"],prompt=r["prompt"]) for r in cases]


def protocol(cases):
    files = [Path(public_worker.__file__),public_worker.ROOT/"model/qwen_eval/run.py"]
    return dict(context=public_worker.CONTEXT,max_tokens=public_worker.CAP,device="gpu",
                decoding="greedy",packet_sha256=public.digest(prompts(cases)),
                worker={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files})


def collect():
    if CONTROL.exists():
        raise FileExistsError(CONTROL)
    cases = blind12.cases()
    report = dict(**protocol(cases),models=[])
    for key in MODELS:
        print("Collecting",key,flush=True)
        result = public.infer(key,prompts(cases),WEIGHTS.get(key))
        if (result["model"]!=key or [r["id"] for r in result["cases"]]!=[c["id"] for c in cases]
                or (key in WEIGHTS and result["provenance"]["weights"]!=WEIGHTS[key])):
            raise ValueError("Mismatched baseline")
        report["models"].append(result)
    save(CONTROL,report)


if __name__=="__main__":
    collect()
