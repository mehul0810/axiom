"""Independent 3.2r reading comparison, with Nano 3.1 as the sole historical control."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from evals import nano32_confirm_worker as reader, nano32_reading as reading
from evals.nano32_reading import (BASE, HISTORY, digest, historical_rows, prepare, prior,
                                  public, public_worker, save, scores, study, worker)

KEY = reader.KEY
MODELS = (KEY, BASE, *worker.PEERS)
REPORT = Path(__file__).with_suffix(".json")
FIRST = REPORT.with_name("nano32_confirm_read_first.json")
RUN = prepare.RUN / "confirm_read"


def check_packet(fresh, groups):
    if (worker.CAP != 32 or len(fresh) != 80 or set(groups) != {k for k, _, _ in HISTORY}
            or any(len(groups[k]) != n for k, n, _ in HISTORY)
            or len({r["prompt"] for r in fresh + historical_rows(groups)}) != 408
            or len({r["passage"] for r in fresh}) != 60
            or sorted(Counter(r["style"] for r in fresh).values()) != [40, 40]
            or Counter(r["position"] for r in fresh) != {i: 20 for i in range(4)}
            or Counter((r["skill"], r["change"]) for r in fresh)
            != {(s, c): 10 for s in study.data.SKILLS for c in ("facts", "question")}):
        raise ValueError("Incomplete or unbalanced 3.2r reading packet")
    for a, b in zip(fresh[::2], fresh[1::2], strict=True):
        if (any(a[k] != b[k] for k in ("style", "skill", "change", "choices"))
                or a["expected"] == b["expected"]
                or (a["passage"] == b["passage"]) != (a["change"] == "question")
                or (a["control"] == b["control"]) != (a["change"] == "facts")):
            raise ValueError("Broken 3.2r contrast pair")


def inputs():
    from evals import nano32_confirm_blind as blind
    from model.nano32 import conservative
    fresh = blind.rows()
    groups, old_stamp, _ = prior.inputs()
    check_packet(fresh, groups)
    old = json.loads(prior.REPORT.read_text())
    first = json.loads(public_worker.verified(prior.FIRST, old["first"]))
    if (old["identity"] != old_stamp or first != {k: old[k] for k in ("identity", "runs", "models")}
            or set(first["runs"]) != set(prior.MODELS)):
        raise ValueError("Changed Nano 3.1 reading identity or seal")
    pin = conservative.verify()
    modules = (reader, reading, reading.reader, prior, prior.reader, prior.prior, conservative,
               blind, study, study.data, worker, scores, worker.nano, public_worker, public)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules), conservative.PIN,
             prior.REPORT, prior.FIRST, study.data.HERE / "reading_peers.py",
             study.data.HERE / "nano29_peers.py", study.data.HERE / "nano29_peers.json",
             prepare.ROOT / "axiom_models.py"]
    stamp = dict(candidate=KEY, score_key=reading.KEY, files=prepare.files(paths),
                 weights=pin["weights"], parent=pin["parent"],
                 base={k: old_stamp[k] for k in ("parent", "weights")},
                 tasks=public.digest(dict(fresh=fresh, history=groups)), cap=worker.CAP,
                 context=2048, decoding="greedy")
    return fresh, groups, stamp, old


def validate(key, arm, n, stamp):
    if (key not in MODELS or arm["model"] != key or stamp["candidate"] != KEY
            or stamp["score_key"] != reading.KEY):
        raise ValueError("Unexpected 3.2r reading model")
    # The shared validator uses a fixed candidate slot. Never rewrite a saved arm.
    slot = reading.KEY if key == KEY else key
    reading.validate(slot, dict(arm, model=slot), n, stamp)


def collect_arm(key, rows, stamp, first):
    packet = study.unlabeled(rows)
    identity = dict(inputs=public.digest(packet), model=key, stamp=stamp)
    path = RUN / (key + ".json")
    if first is None and not path.exists():
        print("Collecting", key, len(rows), flush=True)
        if key in worker.PEERS:
            arm = study.invoke(key, packet)
        else:
            process = subprocess.run([sys.executable, "-IB", reader.__file__, key], input=json.dumps(packet),
                                     text=True, stdout=subprocess.PIPE, timeout=2400, check=True)
            arm = json.loads(process.stdout)
        validate(key, arm, len(rows), stamp)
        save(path, dict(identity=identity, arm=arm))
    sha = digest(path) if first is None else first["runs"][key]
    data = json.loads(public_worker.verified(path, sha))
    if data["identity"] != identity:
        raise ValueError("Changed 3.2r reading inputs")
    validate(key, data["arm"], len(rows), stamp)
    return sha, data["arm"]


def run(collect=False):
    if collect:
        if REPORT.exists():
            raise FileExistsError(REPORT)
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    expected = None if collect else json.loads(REPORT.read_text())
    fresh, groups, stamp, old = inputs()
    if collect:
        first = json.loads(FIRST.read_text()) if FIRST.exists() else None
    else:
        first = json.loads(public_worker.verified(FIRST, expected["first"]))
    if first is not None and (first["identity"] != stamp or set(first["runs"]) != set(MODELS)
                              or set(first["models"]) != set(MODELS)):
        raise ValueError("Changed 3.2r first-response seal")
    history = historical_rows(groups)
    _, archived = prior.collect_arm(BASE, history, old["identity"], old)
    runs, models, arms = {}, {}, {}
    for key in MODELS:
        rows = fresh + history if key == KEY else fresh
        runs[key], arm = collect_arm(key, rows, stamp, first)
        models[key], arms[key] = arm["identity"], arm["rows"]
    seal = dict(identity=stamp, runs=runs, models=models)
    if first is None:
        save(FIRST, seal)
    if json.loads(FIRST.read_text()) != seal:
        raise ValueError("Changed 3.2r reading responses")
    # Translate only the scoring dictionary, after verifying and sealing true model names.
    arms[reading.KEY] = arms.pop(KEY)
    result = dict(**seal, first=digest(FIRST), **reading.reconcile(fresh, groups, arms, old, archived))
    if inputs()[2] != stamp or digest(FIRST) != result["first"]:
        raise ValueError("Inputs changed during 3.2r comparison")
    if collect:
        save(REPORT, result)
        expected = json.loads(REPORT.read_text())
    if result != expected:
        raise ValueError("3.2r reading recount failed")
    for name, block in (("fresh", result["fresh"]), ("original_boundary", result["original_boundary"]),
                        *result["history"].items(), ("retained", result["retained"])):
        print(name, "exact ranked paired-exact paired-ranked")
        for key, row in block["results"].items():
            print(KEY if key == reading.KEY else key, row["exact"]["correct"], row["ranked"]["correct"],
                  row["exact"]["both"], row["ranked"]["both"])
        print("Changes", block["changes"]["exact"], block["changes"]["ranked"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="collect and seal 3.2r first responses once")
    run(parser.parse_args().collect)
