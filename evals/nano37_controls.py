"""Seal first answers independently of the 3.7 fit. All raw submissions stay local."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from evals import nano36_reading as old, nano37_generate as worker, public, public_worker, reading_peers
from evals.nano37_generate import BASE, KEY, MODELS, PEERS
from evals.nano12_controls import save
from model.nano.data import BASE as STORAGE
from model.nano11.sources import digest
from model.nano26.prepare import files

RUN = STORAGE/"experiment37"/"comparison"
PIN = Path(__file__).with_suffix(".json")
PRIOR = "ce1088676d2c0176ce65d75df76d33ec184436e37f60042209e28f011cc396d1"


def previous():
    report = json.loads(public_worker.verified(old.REPORT, PRIOR))
    first = json.loads(public_worker.verified(old.FIRST, report["first"]))
    if first != {k:report[k] for k in first}:
        raise ValueError("Inconsistent 3.5 comparison")
    return first


def questions():
    from evals import nano37_panel as panel
    fresh, pairs = panel.rows(), panel.missing()
    extra = [qa for pair in pairs for qa in pair]
    if (len(fresh) != 160 or len(pairs) != 40 or len(extra) != 80
            or any(a == "unknown" or b != "unknown" or x == y for (x,a),(y,b) in pairs)
            or len({row["prompt"] for row in fresh} | {q for q,_ in extra}) != 240):
        raise ValueError("Incomplete reading or missing-fact controls")
    for a,b in zip(fresh[:80],fresh[80:],strict=True):
        if a["style"] == b["style"] or any(a[k] != b[k] for k in ("passage","expected","choices","skill")):
            raise ValueError("Unmatched reading questions")
    return fresh, extra


def public_rows():
    rows, extra = questions()
    return old.old.reader.study.unlabeled(rows) + [dict(prompt=q) for q,_ in extra]


def stamp():
    from evals import nano37_panel as panel
    from model.nano36 import runtime
    from evals import nano36_generate, nano36_panel, reading_cases
    first = previous()
    paths = [Path(m.__file__) for m in (worker, worker.worker, nano36_generate, reading_peers,
                                      panel, nano36_panel, reading_cases, runtime)]
    pin = runtime.verify()
    models = {k:first["models"][k] for k in (BASE,*PEERS)}
    if models[BASE] != {k:pin[k] for k in ("weights","parent")}:
        raise ValueError("Changed baseline")
    return dict(files=files([Path(__file__), old.REPORT, old.FIRST, runtime.PIN,*paths]),
                models=models, questions=public.digest(questions()), cap=32, decoding="greedy")


def arm(name, key, rows, identity, sha=None, cap=32):
    path = RUN/(name+".json")
    worker.check(key, rows, cap)
    inputs = dict(model=key, identity=identity, packet=public.digest(rows), cap=cap,
                  worker=digest(Path(worker.__file__)))
    if sha is None and not path.exists():
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
        print("Collecting",name,len(rows),flush=True)
        proc = subprocess.run([sys.executable,"-IB",worker.__file__,key,str(cap)], check=True, timeout=3600,
                              input=json.dumps(rows), text=True, stdout=subprocess.PIPE)
        save(path,dict(inputs=inputs, output=json.loads(proc.stdout)))
    sha = sha or digest(path)
    record = json.loads(public_worker.verified(path,sha))
    out = record["output"]
    if (record["inputs"] != inputs or out["model"] != key or out["identity"] != identity
            or len(out["rows"]) != len(rows)):
        raise ValueError("Changed first answer inputs")
    for i,(q,r) in enumerate(zip(rows,out["rows"],strict=True),1):
        if r["index"] != i or type(r["answer"]) is not str:
            raise ValueError("Missing answer")
        if key not in PEERS and (type(r["stopped"]) != bool or not 1 <= r["generation_tokens"] <= cap
                                or (not r["stopped"] and r["generation_tokens"] != cap)):
            raise ValueError("Wrong generation length")
        if "choices" in q and ("spaced" not in r or key not in PEERS and "original" not in r):
            raise ValueError("Missing ranking")
    return sha, out["rows"]


def controls(collect=False):
    if collect and PIN.exists():
        raise FileExistsError(PIN)
    evidence = stamp()
    runs, answers = {}, {}
    rows = public_rows()
    first = None if collect else json.loads(PIN.read_text())
    for key, identity in evidence["models"].items():
        sha = None if collect else first["runs"][key]
        if not collect and (type(sha) is not str or len(sha) != 64):
            raise ValueError("Expected existing answer digest")
        runs[key], answers[key] = arm("fresh-"+key,key,rows,identity,sha)
    result = dict(identity=evidence, runs=runs)
    if evidence != stamp():
        raise ValueError("Changed controls")
    if collect:
        save(PIN, result)
    if result != json.loads(PIN.read_text()):
        raise ValueError("Different control evidence")
    return answers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    print("Verified controls", list(controls(parser.parse_args().collect)))
