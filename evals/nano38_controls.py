"""Collect the frozen baselines before the 3.8 readout. Keep individual answers local."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from evals import nano37_reading as old, nano38_generate as worker, public, public_worker
from evals import reading_collect as study, reading_peers, reading_scores
from evals.nano38_generate import BASE, KEY, MODELS, PEERS, RAW
from evals.nano12_controls import save
from model.nano.data import BASE as STORAGE
from model.nano11.sources import digest
from model.nano26.prepare import files

RUN = STORAGE / "experiment38" / "comparison"
PIN = Path(__file__).with_suffix(".json")
PRIOR = "bd47039a98410feba5bcd39a55c467c5832aeb195fd99035acca07c57a689fa9"


def previous():
    report = json.loads(public_worker.verified(old.REPORT, PRIOR))
    first = json.loads(public_worker.verified(old.FIRST, report["first"]))
    if first != {k: report[k] for k in first} or first["candidate"] != BASE:
        raise ValueError("Inconsistent 3.7 comparison")
    return first


def questions():
    from evals import nano38_panel as panel
    fresh, pairs = panel.rows(), panel.missing()
    extra = [qa for pair in pairs for qa in pair]
    if (len(fresh) != 160 or len(pairs) != 40 or len(extra) != 80
            or any(a == "unknown" or b != "unknown" or x == y for (x, a), (y, b) in pairs)
            or len({row["prompt"] for row in fresh} | {q for q, _ in extra}) != 240):
        raise ValueError("Incomplete reading or missing-fact controls")
    for a, b in zip(fresh[:80], fresh[80:], strict=True):
        if ({a["style"], b["style"]} != set(old.STYLES) or a["control"] == b["control"]
                or any(a[k] != b[k] for k in ("passage", "expected", "choices", "skill", "change", "position"))):
            raise ValueError("Unmatched reading questions")
    return fresh, extra


def public_rows():
    rows, extra = questions()
    return study.unlabeled(rows) + [dict(prompt=q) for q, _ in extra]


def stamp():
    from evals import nano38_panel as panel, nano37_panel, nano36_panel, nano36_generate, reading_cases
    from model.nano31 import runtime as trunk
    from model.nano37 import runtime
    first = previous()
    modules = (worker, worker.worker, worker.previous, nano36_generate, reading_peers, study, reading_scores,
               panel, nano37_panel, nano36_panel, reading_cases, runtime, trunk, worker.nano)
    pin, base = runtime.verify(), trunk.verify()
    models = {k: first["models"][k] for k in (BASE, *PEERS)}
    if models[BASE] != worker.identity(BASE, pin) or pin["parent"] != base["weights"]:
        raise ValueError("Changed baseline")
    paths = [Path(__file__), old.REPORT, old.FIRST, runtime.PIN, trunk.PIN, *(Path(m.__file__) for m in modules)]
    return dict(files=files(paths), models=models, unassisted={RAW[0]: worker.identity(RAW[0], base)},
                questions=public.digest(questions()), cap=32, decoding="greedy")


def validate(out, key, identity, rows, cap):
    if out["model"] != key or out["identity"] != identity or len(out["rows"]) != len(rows):
        raise ValueError("Changed first response inputs")
    for i, (q, r) in enumerate(zip(rows, out["rows"], strict=True), 1):
        if type(r["index"]) is not int or r["index"] != i or type(r["answer"]) is not str:
            raise ValueError("Missing answer")
        if key not in PEERS and (type(r["stopped"]) is not bool or type(r["generation_tokens"]) is not int
                                 or not 1 <= r["generation_tokens"] <= cap
                                 or not r["stopped"] and r["generation_tokens"] != cap):
            raise ValueError("Wrong generation length")
        if "choices" in q:
            for boundary in (("spaced",) if key in PEERS else ("spaced", "original")):
                # Validate likelihoods without exposing the correct response here.
                if boundary not in r:
                    raise ValueError("Missing ranking")
                reading_scores.predictions(dict(q, expected=q["choices"][0]), dict(r[boundary], answer=r["answer"]))


def arm(name, key, rows, identity, sha=None, cap=32):
    path = RUN / (name + ".json")
    worker.check(key, rows, cap)
    inputs = dict(model=key, identity=identity, packet=public.digest(rows), cap=cap,
                  worker=digest(Path(worker.__file__)))
    if sha is None and not path.exists():
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
        print("Collecting", name, len(rows), flush=True)
        proc = subprocess.run([sys.executable, "-IB", worker.__file__, key, str(cap)], check=True, timeout=3600,
                              input=json.dumps(rows), text=True, stdout=subprocess.PIPE)
        out = json.loads(proc.stdout)
        validate(out, key, identity, rows, cap)
        save(path, dict(inputs=inputs, output=out))
    if sha is None:
        sha = digest(path)
    record = json.loads(public_worker.verified(path, sha))
    if record["inputs"] != inputs:
        raise ValueError("Different first response packet")
    validate(record["output"], key, identity, rows, cap)
    return sha, record["output"]["rows"]


def controls(collect=False):
    if collect and PIN.exists():
        raise FileExistsError(PIN)
    evidence = stamp()
    models = {**evidence["models"], **evidence["unassisted"]}
    runs, answers = {}, {}
    rows = public_rows()
    first = None if collect else json.loads(PIN.read_text())
    if not collect:
        old.check_runs(first["runs"], models)
        if first["identity"] != evidence:
            raise ValueError("Changed comparison inputs")
    for key, identity in models.items():
        sha = None if collect else first["runs"][key]
        runs[key], answers[key] = arm("fresh-" + key, key, rows, identity, sha)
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
