"""Raw Nano 2.2 pilot retention and teacher-forced validation, including EOS."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from axiom_resources import Planner, model_session
from evals.nano12_controls import save
from evals.nano20_language import measure
from evals.nano21_language import earlier
from evals.nano21_worker import BASE
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest
from model.nano16 import language
from model.nano18.train import validation
from model.nano21 import apple, runtime
from model.nano22 import prepare, train

REPORT = Path(__file__).with_suffix(".json")
TOTALS = dict(familiar=1792, earlier=384)
BASELINE = dict(familiar=787, earlier=271)


def retention_rows(tok):
    rows = dict(familiar=language.familiar(tok), earlier=earlier(prepare.parent_data()["dev"], tok))
    for kind, count in TOTALS.items():
        if len(rows[kind]) != count or {row[0] for row in rows[kind]} != set(range(count)):
            raise ValueError(f"Incomplete or duplicate {kind} IDs")
    return rows


def compare(correct):
    if {kind:len(ids) for kind, ids in correct[BASE].items()} != BASELINE:
        raise ValueError("Cannot reproduce raw 2.1 retention")
    return {arm:{kind:language.delta(correct[BASE][kind], correct[arm][kind]) for kind in TOTALS}
            for arm in prepare.ARMS}


def development(mx, nn, net, dev, tok, planner):
    result = {}
    for kind in ("instruction", "program"):
        # Keep only the supervised triplet. The Python test cases are for execution grading.
        rows = [row[:3] for row in dev[kind]]
        planner.before_load()
        metrics = validation(mx, nn, net, rows, tok)
        if (metrics["total"] != Counter(row[0] for row in rows)
                or not math.isfinite(metrics["loss"]) or metrics["tokens"] <= 0):
            raise ValueError(f"Invalid {kind} validation")
        result[kind] = metrics
    return result


def identity():
    return dict(source=digest(Path(__file__)), fits=digest(train.PIN))


def main():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    pins = identity()
    fits = train.audit()
    records, manifest = prepare.read()
    dev = records["dev"]
    if manifest != fits["data"] or {k:len(v) for k,v in dev.items()} != manifest["development"]:
        raise ValueError("Different pilot development split")
    paths = {BASE:(runtime.EXPORT/runtime.WEIGHTS, fits["identity"]["parent"])}
    for arm in prepare.ARMS:
        paths[arm] = (prepare.RUN/arm/runtime.WEIGHTS, fits["arms"][arm]["sha256"])
    tok = Tokenizer()
    rows = retention_rows(tok)
    correct, results = {}, {}
    planner = Planner("eco")
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        import mlx.nn as nn
        mx.set_default_device(mx.gpu)
        for key, (file, sha) in paths.items():
            planner.before_load()
            net = apple.language(file, sha, compact=True)
            correct[key] = {k:measure(mx, net, group, planner) for k,group in rows.items()}
            results[key] = development(mx, nn, net, dev, tok, planner)
            del net
            print(key, {k:len(v) for k,v in correct[key].items()}, flush=True)
    retention = compare(correct)
    if train.audit() != fits or identity() != pins:
        raise ValueError("Retention inputs or evaluator changed")
    save(REPORT, dict(**pins, totals=TOTALS, retention=retention, development=results))
    print(json.dumps(retention, indent=2))


if __name__ == "__main__":
    main()
