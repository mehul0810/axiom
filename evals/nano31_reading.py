"""Seal new reading responses once and recount against the verified Nano 3.0 archive."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from evals import nano30_reading as prior, nano31_reader as reader, public, public_worker
from evals import reading_collect as study
from evals.nano12_controls import save
from evals.reading_collect import scores, worker
from model.nano11.sources import digest
from model.nano31 import prepare

BASE, KEY = reader.BASE, reader.KEY
MODELS = (KEY, BASE, *worker.PEERS)
REPORT = Path(__file__).with_suffix(".json")
FIRST = REPORT.with_name("nano31_reading_first.json")
RUN = prepare.RUN / "reading"


def inputs():
    from model.nano31 import runtime
    fresh, structured, _ = prepare.held()
    previous, retention, old_stamp = prior.inputs()
    groups = dict(fresh=fresh, structured=structured, previous=previous, retention=retention)
    if (list(map(len, groups.values())) != [80, 48, 80, 120] or worker.CAP != 32
            or len({r["prompt"] for rows in groups.values() for r in rows}) != 328):
        raise ValueError("Incomplete or repeated reading questions")
    old = json.loads(prior.REPORT.read_text())
    if old["identity"] != old_stamp:
        raise ValueError("Changed Nano 3.0 reading identity")
    pin = runtime.verify()
    paths = [Path(__file__), Path(reader.__file__), Path(prior.__file__), Path(prior.reader.__file__),
             Path(runtime.__file__), runtime.PIN, prepare.PIN, prior.REPORT, Path(study.__file__),
             Path(worker.__file__), Path(scores.__file__), Path(worker.nano.__file__),
             Path(public_worker.__file__), study.data.HERE / "reading_peers.py",
             study.data.HERE / "nano29_peers.py", study.data.HERE / "nano29_peers.json",
             prepare.ROOT / "axiom_models.py"]
    stamp = dict(files=prepare.files(paths), weights=pin["weights"], parent=pin["parent"],
                 base=old_stamp["weights"], tasks=public.digest(groups), cap=worker.CAP,
                 context=2048, decoding="greedy")
    return groups, stamp, old


def validate(key, arm, n, stamp):
    if (key not in MODELS or arm["model"] != key or len(arm["rows"]) != n
            or any(type(r["index"]) is not int or r["index"] != i or type(r["answer"]) is not str
                   for i, r in enumerate(arm["rows"], 1))):
        raise ValueError("Unexpected reading model, first answer or row order")
    info = arm["identity"]
    if key == KEY:
        if info != {k: stamp[k] for k in ("parent", "weights")}:
            raise ValueError("Changed candidate")
        for row in arm["rows"]:
            count = row["generation_tokens"]
            if (type(count) is not int or not 1 <= count <= worker.CAP or type(row["stopped"]) is not bool
                    or not row["stopped"] and count != worker.CAP):
                raise ValueError("Invalid generation length")
    else:
        prior.validate(key, arm, n)
        if key == BASE:
            if info["weights"] != stamp["base"]:
                raise ValueError("Different baseline")
        elif (info["context"] != 2048 or info["max_tokens"] != worker.CAP or info["decoding"] != "greedy"
              or info["choice_prefix"] != ("" if key == "qwen35-4b" else " ")):
            raise ValueError("Unmatched peer protocol")


def collect_arm(key, rows, stamp, expected):
    packet = study.unlabeled(rows)
    identity = dict(inputs=public.digest(packet), model=key, stamp=stamp)
    path = RUN / (key + ".json")
    if expected is None and not path.exists():
        print("Collecting", key, len(rows), flush=True)
        if key in worker.PEERS:
            arm = study.invoke(key, packet)
        else:
            process = subprocess.run([sys.executable, "-IB", reader.__file__, key], input=json.dumps(packet),
                                     text=True, stdout=subprocess.PIPE, timeout=2400, check=True)
            arm = json.loads(process.stdout)
        validate(key, arm, len(rows), stamp)
        save(path, dict(identity=identity, arm=arm))
    sha = digest(path) if expected is None else expected["runs"][key]
    data = json.loads(public_worker.verified(path, sha))
    if data["identity"] != identity:
        raise ValueError("Changed reading inputs")
    validate(key, data["arm"], len(rows), stamp)
    return sha, data["arm"]


def evaluate(rows, arms):
    return dict(results={key: scores.report(rows, outputs) for key, outputs in arms.items()},
                changes=scores.compare(rows, arms[BASE], arms[KEY]))


def contrast(rows, arms, start, convention, peers=False):
    group = {}
    for key in MODELS if peers else (BASE, KEY):
        block = arms[key][start:start + len(rows)]
        group[key] = block if key in worker.PEERS else prior.flatten(block, convention)
    return evaluate(rows, group)


def reconcile(groups, arms, old, archived):
    """Only 3.1 repeats the previous questions. Overlay the sealed 3.0 first answers."""
    fresh, structured = groups["fresh"], groups["structured"]
    previous, retention = groups["previous"], groups["retention"]
    result = dict(fresh=contrast(fresh, arms, 0, "spaced", True),
                  original_boundary=contrast(fresh, arms, 0, "original"),
                  structured=contrast(structured, arms, len(fresh), "spaced", True),
                  structured_original=contrast(structured, arms, len(fresh), "original"))
    replay = {KEY: arms[KEY][len(fresh) + len(structured):], BASE: archived["rows"]}
    for field, original, rows, start, convention in (
            ("previous", "fresh", previous, 0, "spaced"),
            ("previous_original", "original_boundary", previous, 0, "original"),
            ("retention", "retention", retention, len(previous), "original")):
        outcome = contrast(rows, replay, start, convention)
        if outcome["results"][BASE] != old[original]["results"][BASE]:
            raise ValueError("Historical reading scores changed")
        result[field] = outcome
    return result


def run(collect=False):
    if collect:
        if REPORT.exists():
            raise FileExistsError(REPORT)
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    expected = None if collect else json.loads(REPORT.read_text())
    groups, stamp, old = inputs()
    first = None if collect and not FIRST.exists() else json.loads(FIRST.read_text())
    if first is not None and (first["identity"] != stamp or set(first["runs"]) != set(MODELS)):
        raise ValueError("Changed first-response seal")
    common = groups["fresh"] + groups["structured"]
    runs, models, arms = {}, {}, {}
    for key in MODELS:
        rows = common + groups["previous"] + groups["retention"] if key == KEY else common
        runs[key], arm = collect_arm(key, rows, stamp, first)
        models[key], arms[key] = arm["identity"], arm["rows"]
    seal = dict(identity=stamp, runs=runs, models=models)
    if first is None:
        save(FIRST, seal)
    if json.loads(FIRST.read_text()) != seal:
        raise ValueError("Reading responses changed")
    prior_rows = groups["previous"] + groups["retention"]
    _, archived = prior.collect_arm(BASE, prior_rows, old["identity"], old)
    result = dict(**seal, first=digest(FIRST), **reconcile(groups, arms, old, archived))
    if inputs()[1] != stamp or digest(FIRST) != result["first"]:
        raise ValueError("Inputs changed during comparison")
    if collect:
        save(REPORT, result)
        expected = json.loads(REPORT.read_text())
    if result != expected:
        raise ValueError("Reading recount failed")
    for name in ("fresh", "structured", "previous", "previous_original", "retention"):
        print(name, "exact ranked paired-exact paired-ranked")
        for key, row in result[name]["results"].items():
            print(key, row["exact"]["correct"], row["ranked"]["correct"],
                  row["exact"]["both"], row["ranked"]["both"])
        print(result[name]["changes"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="collect and seal first answers once")
    run(parser.parse_args().collect)
