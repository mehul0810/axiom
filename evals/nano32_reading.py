"""Seal a new reading comparison and replay Nano 3.1's complete first-response packet."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from evals import nano31_reading as prior, nano32_reader as reader, public, public_worker
from evals import reading_collect as study
from evals.nano12_controls import save
from evals.reading_collect import scores, worker
from model.nano11.sources import digest
from model.nano32 import prepare

BASE, KEY = reader.BASE, reader.KEY
MODELS = (KEY, BASE, *worker.PEERS)
REPORT = Path(__file__).with_suffix(".json")
FIRST = REPORT.with_name("nano32_reading_first.json")
RUN = prepare.RUN / "reading"
# This is the exact order used by the sealed 3.1 worker. The last packet was
# originally ranked without a leading space. Diagnostics never add new questions.
HISTORY = (
    ("fresh", 80, "original_boundary"),
    ("structured", 48, "structured_original"),
    ("previous", 80, "previous_original"),
    ("retention", 120, None),
)


def historical_rows(groups):
    return [row for name, _, _ in HISTORY for row in groups[name]]


def inputs():
    from model.nano32 import runtime
    fresh, _ = prepare.held()
    groups, old_stamp, _ = prior.inputs()
    old = json.loads(prior.REPORT.read_text())
    first = json.loads(public_worker.verified(prior.FIRST, old["first"]))
    if (old["identity"] != old_stamp or first != {k: old[k] for k in ("identity", "runs", "models")}
            or set(first["runs"]) != set(prior.MODELS)):
        raise ValueError("Changed Nano 3.1 reading identity or seal")
    if (len(fresh) != 80 or worker.CAP != 32
            or any(len(groups[k]) != n for k, n, _ in HISTORY)
            or len({r["prompt"] for r in fresh + historical_rows(groups)}) != 408):
        raise ValueError("Incomplete or repeated reading questions")
    pin = runtime.verify()
    paths = [Path(__file__), Path(reader.__file__), Path(prior.__file__), Path(prior.reader.__file__),
             Path(prior.prior.__file__), Path(runtime.__file__), runtime.PIN, prepare.PIN,
             prior.REPORT, prior.FIRST, Path(study.__file__), Path(worker.__file__),
             Path(scores.__file__), Path(worker.nano.__file__), Path(public_worker.__file__),
             study.data.HERE / "nano32_blind.py", study.data.HERE / "reading_peers.py",
             study.data.HERE / "nano29_peers.py", study.data.HERE / "nano29_peers.json",
             prepare.ROOT / "axiom_models.py"]
    stamp = dict(files=prepare.files(paths), weights=pin["weights"], parent=pin["parent"],
                 base={k: old_stamp[k] for k in ("parent", "weights")},
                 tasks=public.digest(dict(fresh=fresh, history=groups)), cap=worker.CAP,
                 context=2048, decoding="greedy")
    return fresh, groups, stamp, old


def validate(key, arm, n, stamp):
    if key not in MODELS:
        raise ValueError("Unknown reading model")
    if key != KEY:
        prior.validate(key, arm, n, stamp["base"])
        return
    if (arm["model"] != key or len(arm["rows"]) != n
            or arm["identity"] != {k: stamp[k] for k in ("parent", "weights")}):
        raise ValueError("Unexpected candidate or packet length")
    for index, row in enumerate(arm["rows"], 1):
        count = row["generation_tokens"]
        if (type(row["index"]) is not int or row["index"] != index or type(row["answer"]) is not str
                or type(count) is not int or not 1 <= count <= worker.CAP
                or type(row["stopped"]) is not bool or not row["stopped"] and count != worker.CAP):
            raise ValueError("Invalid generation or row order")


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


def transitions(left, right):
    """Count question wins and complete-pair wins separately, resampling whole pairs."""
    def delta(values, *, complete=False):
        # The existing bootstrap resamples two observations per story. Repeat
        # the single outcome of a complete pair only for that resampling step.
        sample = [v for value in values for v in (value, value)] if complete else values
        return dict(gains=values.count(1), losses=values.count(-1),
                    delta_pp=round(100 * sum(values) / len(values), 2),
                    ci95_pp=scores.paired_interval(sample))

    result = {}
    for method in ("exact", "ranked"):
        a, b = scores.outcomes(left, method), scores.outcomes(right, method)
        result[method] = delta([y - x for x, y in zip(a, b, strict=True)])
        pair_delta = [b[i] * b[i + 1] - a[i] * a[i + 1] for i in range(0, len(a), 2)]
        result[method]["pairs"] = delta(pair_delta, complete=True)
    return result


def evaluate(rows, arms, styles=False):
    results = {key: scores.report(rows, responses) for key, responses in arms.items()}
    predictions = {key: [scores.predictions(r, v) for r, v in zip(rows, responses, strict=True)]
                   for key, responses in arms.items()}
    changes = transitions(predictions[BASE], predictions[KEY])
    for field in (("skill", "change", "style") if styles else ("skill", "change")):
        changes[field] = {}
        if any(a[field] != b[field] for a, b in zip(rows[::2], rows[1::2], strict=True)):
            raise ValueError("Split story in reading breakdown")
        for value in sorted({row[field] for row in rows}):
            subset = {key: [v for r, v in zip(rows, values, strict=True) if r[field] == value]
                      for key, values in predictions.items()}
            changes[field][value] = transitions(subset[BASE], subset[KEY])
            if field == "style":
                for key, values in subset.items():
                    results[key].setdefault(field, {})[value] = scores.summarize(values)
    return dict(results=results, changes=changes)


def reconcile(fresh, groups, arms, old, archived):
    flatten = prior.prior.flatten
    history = historical_rows(groups)
    if (set(arms) != set(MODELS) or any(len(v) != len(fresh) + (len(history) if k == KEY else 0)
                                        for k, v in arms.items())
            or len(archived["rows"]) != len(history)):
        raise ValueError("Incomplete reading responses")
    block = {key: values[:len(fresh)] for key, values in arms.items()}
    primary = {k: v if k in worker.PEERS else flatten(v, "spaced") for k, v in block.items()}
    original = {k: flatten(block[k], "original") for k in (BASE, KEY)}
    result = dict(fresh=evaluate(fresh, primary, styles=True),
                  original_boundary=evaluate(fresh, original, styles=True), history={})
    replay = {BASE: archived["rows"], KEY: arms[KEY][len(fresh):]}
    combined = {BASE: [], KEY: []}
    start = 0
    for name, _, diagnostic in HISTORY:
        rows = groups[name]
        end = start + len(rows)
        for field, boundary in ((name, "spaced" if diagnostic else "original"), (diagnostic, "original")):
            if not field:
                continue
            outputs = {k: flatten(v[start:end], boundary) for k, v in replay.items()}
            outcome = evaluate(rows, outputs)
            if outcome["results"][BASE] != old[field]["results"][BASE]:
                raise ValueError("Historical reading scores changed")
            result["history"][field] = outcome
            if field == name:
                for key in combined:
                    combined[key].extend(outputs[key])
        start = end
    result["retained"] = evaluate(history, combined)
    return result


def run(collect=False):
    if collect:
        if REPORT.exists():
            raise FileExistsError(REPORT)
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    expected = None if collect else json.loads(REPORT.read_text())
    fresh, groups, stamp, old = inputs()
    first = None if collect and not FIRST.exists() else json.loads(FIRST.read_text())
    if first is not None and (first["identity"] != stamp or set(first["runs"]) != set(MODELS)):
        raise ValueError("Changed first-response seal")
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
        raise ValueError("Reading responses changed")
    result = dict(**seal, first=digest(FIRST), **reconcile(fresh, groups, arms, old, archived))
    if inputs()[2] != stamp or digest(FIRST) != result["first"]:
        raise ValueError("Inputs changed during comparison")
    if collect:
        save(REPORT, result)
        expected = json.loads(REPORT.read_text())
    if result != expected:
        raise ValueError("Reading recount failed")
    for name, block in (("fresh", result["fresh"]), ("original_boundary", result["original_boundary"]),
                        *result["history"].items(), ("retained", result["retained"])):
        print(name, "exact ranked paired-exact paired-ranked")
        for key, row in block["results"].items():
            print(key, row["exact"]["correct"], row["ranked"]["correct"],
                  row["exact"]["both"], row["ranked"]["both"])
        for method in ("exact", "ranked"):
            print(method, block["changes"][method])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="collect and seal first answers once")
    run(parser.parse_args().collect)
