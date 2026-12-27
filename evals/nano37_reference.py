"""Verify exact CPU prose replay against the original full-precision 3.6 measurement."""
import argparse
import math
import re
from pathlib import Path

from axiom_resources import Planner, model_session
from evals import nano36_reference as old, nano37_history as history
from evals.nano36_prose import measure
from evals.nano37_history import BASE, KEY, digest, files, public, save, verified
from evals.nano35_report import load
from model.nano37 import runtime

REPORT = Path(__file__).with_suffix(".json")
PRIOR = "766846cf5190b9cf367a894d5ee7bfd607f029756b4fc3c7ffd5e05b32678559"


def stamp():
    data = history.shared.prepare
    prior = verified(old.REPORT, PRIOR)
    for path,sha in prior["files"].items():
        if digest(data.ROOT/path) != sha:
            raise ValueError("Changed 3.6 reference source")
    if (prior["device"] != "cpu" or not prior["matched"] or prior["runs"][1]!=prior["runs"][2]
            or prior["runs"][1]["model"] != BASE or load(runtime.PIN)["baseline"] != load(old.runtime.PIN)["weights"]):
        raise ValueError("Unmatched baseline")
    return files([Path(__file__),old.REPORT,history.PIN,runtime.PIN,*[data.ROOT/p for p in prior["files"]]])


def check(rows):
    if (len(rows) != 3 or rows[0]!=load(old.REPORT)["runs"][1] or [r["model"] for r in rows]!=[BASE,KEY,KEY]
            or any(r["host"]["targets"]!=36217 for r in rows)):
        raise ValueError("Incomplete CPU reference")
    for row in rows:
        host = row["host"]
        loss = host["loss"]
        if (type(host["targets"]) is not int or type(loss) not in (float,int) or
                not math.isfinite(loss) or loss<0 or
                any(not isinstance(sha,str) or not re.fullmatch("[a-f0-9]{64}",sha)
                    for sha in (host.get("token_digest"),row.get("mlx_digest")))):
            raise ValueError("Invalid loss or digest")
    return dict(matched=rows[1]==rows[2],unchanged=rows[0]["host"]==rows[1]["host"],
                nonincreasing=rows[1]["host"]["loss"]<=rows[0]["host"]["loss"])


def collect():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    inputs = stamp()
    data = history.shared.prepare
    pin = load(history.PIN)
    original = verified(history.RUN/"retention.json",pin["runs"]["retention"])
    texts = data.prior.encode_prose(data.read()["text_test"],history.worker.nano.Tokenizer())
    if (original["identity"] != pin["identity"] or len(texts)!=331 or
            [len(x)-1 for x in texts] != original["run"]["lengths"]):
        raise ValueError("Changed passage inputs")
    trials = [load(old.REPORT)["runs"][1]]
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        import mlx.nn as nn
        mx.set_default_device(mx.cpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        for _ in range(2):
            net = runtime.load()
            if mx.default_device()!=mx.cpu:
                raise ValueError("Expected CPU")
            result, legacy = measure(mx,nn,net,texts,planner)
            del net
            trials.append(dict(model=KEY,host=result,mlx_digest=public.digest(legacy)))
            print(result,flush=True)
    if inputs != stamp():
        raise ValueError("Evidence changed")
    save(REPORT,dict(files=inputs,device="cpu",runs=trials,**check(trials)))


def read():
    record = load(REPORT)
    rows = record["runs"]
    if record != dict(files=stamp(),device="cpu",runs=rows,**check(rows)):
        raise ValueError("Changed CPU measurement")
    return record


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect",action="store_true")
    if parser.parse_args().collect:
        collect()
    evidence = read()
    if not evidence["matched"]:
        raise ValueError("CPU replay differed")
    print("Exact CPU replay, unchanged from 3.6:",evidence["unchanged"])
