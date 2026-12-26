"""Ungraded, prompt-only control collection for previously unused public samples."""
import json
from pathlib import Path
import subprocess
import sys

from axiom_models import pinned_snapshot
from evals import holdout18, nano12_controls as base, nano17_bridge_worker as parent
from evals import public, public_worker
from model.nano11.sources import digest
from model.nano_lab.engine import PARENT_SHA

DIRECTORY = public.CACHE/"controls18"
CONTROLS = (*public_worker.MODELS,public_worker.NANO11,parent.KEYS[-1])
PINS = Path(__file__).with_name("nano18_pins.json")


def invoke(worker,rows,*args):
    result = subprocess.run([sys.executable,"-IB",worker.__file__,*args],text=True,
        input=json.dumps(base.prompts(rows)),stdout=subprocess.PIPE,
        timeout=max(1800,45*len(rows)),check=True)
    return json.loads(result.stdout)


def validate(key,record,rows):
    arm = record["run"]
    if (record["packet"]!=base.protocol(rows) or arm["model"]!=key or
            [r["id"] for r in arm["cases"]]!=[r["id"] for r in rows]):
        raise ValueError("Wrong packet or model")
    pin = arm["provenance"]
    if key==parent.KEYS[-1]:
        if pin!=parent.checked() or arm["mode"]!=pin["selected"]:
            raise ValueError("Wrong previous model")
    elif key=="qwen35-4b":
        if pin["revision"]!=pinned_snapshot(key)[0]:
            raise ValueError("Unpinned external control")
    elif pin["weights"]!=(PARENT_SHA if key==public_worker.NANO11 else public_worker.CHECKPOINTS[key][1]):
        raise ValueError("Different generator")
    return arm


def collect(name,rows):
    folder = DIRECTORY/name
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    if len({c["id"] for c in rows})!=len(rows):
        raise ValueError("Duplicate evaluation IDs")
    for key in CONTROLS:
        file = folder/(key+".json")
        if not file.exists():
            print("Collecting",name,key,len(rows),flush=True)
            if key==parent.KEYS[-1]:
                run = invoke(parent,rows,"--full")[-1]
            else:
                run = public.infer(key,base.prompts(rows),PARENT_SHA if key==public_worker.NANO11 else None)
            base.save(file,dict(packet=base.protocol(rows),run=run))
        validate(key,json.loads(file.read_text()),rows)


def pins(name):
    return {key:digest(DIRECTORY/name/(key+".json")) for key in CONTROLS}


def read(name,rows):
    expected = json.loads(PINS.read_text())[name]
    if set(expected)!=set(CONTROLS):
        raise ValueError("Missing control")
    result = []
    for key in CONTROLS:
        data = json.loads(public_worker.verified(DIRECTORY/name/(key+".json"),expected[key]))
        result.append(validate(key,data,rows))
    return result


if __name__=="__main__":
    from evals import holdout18_code
    collect("holdout",holdout18.cases())
    collect("code",holdout18_code.cases())
    frozen = {name:pins(name) for name in ("holdout","code")}
    if not PINS.exists():
        base.save(PINS,frozen)
    if frozen!=json.loads(PINS.read_text()):
        raise ValueError("Controls differ from pinned first responses")
