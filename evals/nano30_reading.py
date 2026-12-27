"""Independent paired reading evaluation and strict replay of the previous 120 questions."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from evals import nano30_reader as reader, public, public_worker, reading_collect as study
from evals.nano12_controls import save
from evals.reading_collect import scores, worker
from model.nano11.sources import digest
from model.nano30 import prepare, runtime

BASE, KEY = reader.BASE, reader.KEY
MODELS = (KEY, BASE, *worker.PEERS)
REPORT = Path(__file__).with_suffix(".json")
RUN = prepare.RUN/"reading"


def inputs():
    record = json.loads(prepare.PIN.read_text())
    packet = prepare.held()
    if record["held"] != public.digest(packet) or record["sources"] != prepare.sources():
        raise ValueError("Changed held-out tasks")
    previous = study.data.read()["blind"]
    paths = [Path(__file__), Path(reader.__file__), runtime.PIN, runtime.FIT, prepare.PIN,
             Path(study.__file__), Path(worker.__file__), Path(scores.__file__),
             study.PINS["comparison"], study.data.PIN, study.data.HERE/"reading_peers.py"]
    stamp = dict(files=prepare.prior.prior.prior.old.files(paths), old=public.digest(previous),
                 fresh=public.digest(packet[0]), cap=worker.CAP, weights=runtime.verify()["weights"])
    return packet[0], previous, stamp


def validate(key, arm, n):
    if key in worker.PEERS:
        study.validate(key, arm, n)
        return
    pin = (runtime if key == KEY else worker.separate.runtime).verify()
    if (key not in (BASE, KEY) or arm["model"] != key
            or arm["identity"] != {k:pin[k] for k in ("parent", "weights")}
            or [r["index"] for r in arm["rows"]] != list(range(1,n+1))):
        raise ValueError("Mismatched Nano weights or row order")


def collect_arm(key, rows, stamp, expected):
    packet = study.unlabeled(rows)
    identity = dict(inputs=public.digest(packet), model=key, stamp=stamp)
    path = RUN/(key+".json")
    if expected is None and not path.exists():
        print("Collecting", key, len(rows), flush=True)
        if key in worker.PEERS:
            arm = study.invoke(key, packet)
        else:
            result = subprocess.run([sys.executable,"-IB",reader.__file__,key], text=True,
                                    input=json.dumps(packet), stdout=subprocess.PIPE, timeout=2400, check=True)
            arm = json.loads(result.stdout)
        validate(key, arm, len(rows))
        save(path, dict(identity=identity, arm=arm))
    sha = digest(path) if expected is None else expected["runs"][key]
    data = json.loads(public_worker.verified(path, sha))
    if data["identity"] != identity:
        raise ValueError("Different reading inputs")
    arm = data["arm"]
    validate(key, arm, len(rows))
    return sha, arm


def flatten(rows, convention):
    return [dict(answer=r["answer"], **r[convention]) for r in rows]


def evaluate(rows, arms):
    return dict(results={key:scores.report(rows, outputs) for key,outputs in arms.items()},
                changes=scores.compare(rows, arms[BASE], arms[KEY]))


def run(collect=False):
    if collect:
        if REPORT.exists():
            raise FileExistsError(REPORT)
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    expected = None if collect else json.loads(REPORT.read_text())
    fresh, old, stamp = inputs()
    previous = study.check("comparison")
    _, baseline = study.once("comparison", BASE, old, previous["files"], previous)
    if scores.report(old, baseline["rows"]) != previous["results"][BASE]:
        raise ValueError("Historical ranking or exact responses changed")
    runs, models, primary, original = {}, {}, {}, {}
    for key in MODELS:
        packet = fresh+old if key == KEY else fresh
        runs[key], arm = collect_arm(key, packet, stamp, expected)
        models[key] = arm["identity"]
        if key in worker.PEERS:
            primary[key] = arm["rows"]
        else:
            rows = arm["rows"][:len(fresh)]
            primary[key] = flatten(rows, "spaced")
            original[key] = flatten(rows, "original")
            if key == KEY:
                past = flatten(arm["rows"][len(fresh):], "original")
    result = dict(identity=stamp, runs=runs, models=models, fresh=evaluate(fresh, primary),
                  original_boundary=evaluate(fresh, original),
                  retention=evaluate(old, {BASE:baseline["rows"], KEY:past}))
    if inputs()[2] != stamp:
        raise ValueError("Changed reading runs")
    if collect:
        save(REPORT, result)
    if json.loads(REPORT.read_text()) != result:
        raise ValueError("Reading recount failed")
    for group in ("fresh", "original_boundary", "retention"):
        print(group, "total exact ranked question-only paired-exact paired-ranked")
        for key, row in result[group]["results"].items():
            print(key, row["total"], row["exact"]["correct"], row["ranked"]["correct"],
                  row["no_passage"]["correct"], row["exact"]["both"], row["ranked"]["both"])
        print(result[group]["changes"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", action="store_true")
    run(p.parse_args().collect)
