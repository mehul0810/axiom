"""Frozen read-before-generation comparison. Only unlabeled rows cross the worker boundary."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from evals import public,public_worker,reading_cases as data,reading_scores as scores,reading_worker as worker
from evals.nano12_controls import save
from model.nano11.sources import digest

BASE,KEY,PROSE = worker.BASE,worker.KEY,worker.PROSE
DEV = (KEY,BASE,PROSE)
TRIALS = (worker.CONTROL,worker.CONTRAST)
PINS = {name:data.HERE/("reading_"+name+".json") for name in ("baseline","training","comparison")}


def stages(stage):
    if stage=="baseline":
        return "dev",DEV
    choice = decision()
    arms = TRIALS if choice=="contrast" else TRIALS[:1]
    if stage=="training":
        return "dev",arms
    if stage=="comparison":
        run("training",quiet=True)
        return "blind",(*DEV,*arms,*worker.PEERS)
    raise ValueError("Unknown stage")


def identity(stage):
    data.separate.verify()
    paths = [data.PIN,Path(__file__),Path(data.__file__),Path(worker.__file__),Path(scores.__file__),
             data.separate.PIN,data.PLAN]
    if stage!="baseline":
        from model.nano_lab import reading_fit
        paths.extend([PINS["baseline"],reading_fit.PIN,Path(reading_fit.__file__)])
        reading_fit.verify()
    if stage=="comparison":
        from evals import reading_peers,nano29_peers
        paths.extend([PINS["training"],Path(reading_peers.__file__),Path(nano29_peers.__file__),
                      nano29_peers.PINS])
    return data.prepare.prior.prior.old.files(paths)


def check(stage):
    pin = json.loads(PINS[stage].read_text())
    if pin["files"]!=identity(stage):
        raise ValueError("Changed inputs")
    return pin


def decision():
    dev = run("baseline",quiet=True)
    return scores.decision(dev["results"][KEY])


def select(results):
    """Prioritize complete contrasts, then ranking, then free answers. Copy wins ties."""
    candidates = [k for k in TRIALS if k in results]
    def priority(k):
        r = results[k]
        return r["ranked"]["both"],r["ranked"]["correct"],r["exact"]["correct"]
    return max(candidates,key=priority)


def unlabeled(rows):
    return [{k:r[k] for k in ("prompt","control","choices")} for r in rows]


def invoke(key,packet):
    result = subprocess.run([sys.executable,"-IB",worker.__file__,key],input=json.dumps(packet),
                            text=True,stdout=subprocess.PIPE,timeout=2400,check=True)
    return json.loads(result.stdout)


def validate(key,arm,n):
    info = arm["identity"]
    if arm["model"]!=key or [r["index"] for r in arm["rows"]]!=list(range(1,n+1)):
        raise ValueError("Unmatched model or row order")
    if key in DEV:
        first = data.separate.runtime.verify()
        weights = {BASE:first["parent"],KEY:first["weights"],PROSE:data.separate.verify()["weights"]}
        if info["parent"]!=first["parent"] or info["weights"]!=weights[key]:
            raise ValueError("Unmatched Nano")
    elif key in TRIALS:
        from model.nano_lab import reading_fit
        if info["weights"]!=reading_fit.verify()["arms"][key]["weights"]:
            raise ValueError("Changed supervised layer")
    elif key=="qwen35-4b":
        from axiom_models import pinned_snapshot
        if ((info["revision"],info["snapshot_sha256"])!=pinned_snapshot(key)
                or info["enable_thinking"] is not False or info["precision"]!="4bit"):
            raise ValueError("Changed Qwen reference")
    else:
        from evals.nano29_peers import verify
        ref = verify(key)
        if any(info[k]!=ref[k] for k in ("repo","revision","weights","precision","format")):
            raise ValueError("Changed peer reference")


def once(stage,key,rows,files,expected):
    path = data.RUN/f"{stage}-{key}.json"
    packet = unlabeled(rows)
    identity = dict(files=files,key=key,inputs=public.digest(packet))
    if expected is None and not path.exists():
        print("Collecting",key,flush=True)
        arm = invoke(key,packet)
        validate(key,arm,len(rows))
        save(path,dict(identity=identity,run=arm))
    sha = digest(path) if expected is None else expected["runs"][key]
    item = json.loads(public_worker.verified(path,sha))
    arm = item["run"]
    validate(key,arm,len(rows))
    if item["identity"]!=identity:
        raise ValueError("Unmatched first responses")
    return sha,arm


def run(stage,collect=False,quiet=False):
    path = PINS[stage]
    if collect and path.exists():
        raise FileExistsError(path)
    split,models = stages(stage)
    data.RUN.mkdir(mode=0o700,exist_ok=True)
    rows = data.read()[split]
    stamp = identity(stage)
    expected = None if collect else check(stage)
    runs,records,models_used = {},{},{}
    for key in models:
        runs[key],arm = once(stage,key,rows,stamp,expected)
        records[key],models_used[key] = arm["rows"],arm["identity"]
    if stamp!=identity(stage) or data.read()[split]!=rows:
        raise ValueError("Inputs changed during comparison")
    results = {k:scores.report(rows,v) for k,v in records.items()}
    comparisons = {}
    for left,right in ((BASE,KEY),(KEY,PROSE),(KEY,worker.CONTROL),
                       (KEY,worker.CONTRAST),TRIALS):
        if left in records and right in records:
            comparisons[left+" to "+right] = scores.compare(rows,records[left],records[right])
    record = dict(files=stamp,split=split,cap=worker.CAP,runs=runs,models=models_used,
                  results=results,changes=comparisons)
    if stage=="training":
        record["selected"] = select(results)
    if stage=="comparison":
        record["selected"] = check("training")["selected"]
    if collect:
        save(path,record)
    if record!=json.loads(path.read_text()):
        raise ValueError("Recount failed")
    if quiet:
        return record
    for key,r in results.items():
        print(key,{k:r[k]["correct"] for k in ("exact","ranked","adjusted","no_passage")},
              "pairs",r["ranked"]["both"],"same",r["ranked"]["unchanged"])
    if stage=="baseline":
        print("Decision from instruction development only",scores.decision(results[KEY]))
    else:
        print("Selected on development",record["selected"])
    return record


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=PINS)
    p.add_argument("--collect",action="store_true",help="collect first responses once")
    args = p.parse_args()
    run(args.stage,args.collect)
