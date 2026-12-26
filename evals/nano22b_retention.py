"""Check raw earlier successes and replay the installed decoder's routing policy."""
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from axiom_resources import Planner, model_session
from evals import nano13_retention, nano21_collect as previous, nano21_worker as parent
from evals import nano22_retention as pilot, public, public_transfer
from evals.nano12_controls import prompts, save
from evals.public_worker import CAP
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano16.language import delta
from model.nano21 import apple, runtime
from model.nano22 import balanced_data as data, balanced_runtime as trial, balanced_train as train

REPORT = Path(__file__).with_suffix(".json")
SIZES = dict(reading=24, history_excluding_expanded=2176, familiar=1792)


def identity():
    files = [Path(m.__file__) for m in (pilot, trial, parent, previous, public_transfer, nano13_retention)]
    files += [previous.PINS, previous.ROUTES]
    return dict(source=digest(Path(__file__)), fits=digest(train.PIN),
                evidence={p.name: digest(p) for p in files})


def compare(correct):
    baseline = correct[parent.BASE]
    if {k:len(ids) for k, ids in baseline.items()} != pilot.BASELINE:
        raise ValueError("Cannot reproduce raw 2.1 retention")
    return {arm:{kind:delta(baseline[kind], correct[arm][kind]) for kind in pilot.TOTALS}
            for arm in data.ARMS}


def replay(mx, net, tok, requests, routes, planner):
    """Only IDs, prompts and archived route records are needed for generation."""
    answers = {}
    for i, (request, row) in enumerate(zip(requests, routes, strict=True)):
        if i % 64 == 0:
            planner.before_load()
        if set(request) != {"id", "prompt"} or request["id"] != row["id"]:
            raise ValueError("Wrong prompt or extra fields")
        ids = nano.prompt_ids(tok, request["prompt"], CAP)
        route, value = net.decide(tok.decode(ids[2:-1]))
        if len(ids) != row["prompt_tokens"]:
            raise ValueError("Changed token count")
        if row["route"] != "header":
            if route != row["route"] or (route != "fallback" and
                    tok.decode(tok.encode(value)[:CAP]) != row["answer"]):
                raise ValueError("Changed inherited route or answer")
            continue
        if route not in ("header", "program") or planner(CAP).check().max_tokens < CAP:
            raise ValueError("Unsupported route or insufficient budget")
        answer = parent.completion(*runtime.generate_counted(mx, net, tok, ids, CAP))
        if answer["route"] != route:
            raise ValueError("Unstable header route")
        answers[i] = answer
    return answers


def integrated(cases, rows, answers, familiar):
    if len(cases) != sum(SIZES.values()) or len(rows) != len(cases):
        raise ValueError("Incomplete integrated regression set")
    if set(answers) != {i for i,r in enumerate(rows) if r.get(parent.KEY, {}).get("route") == "header"}:
        raise ValueError("Missing or unexpected header response")
    split = len(cases) - SIZES["familiar"]
    expected = {}
    for i, (case, (_, prompt, target)) in enumerate(zip(cases[split:], familiar, strict=True), split):
        if prompt != case["prompt"]:
            raise ValueError("Changed familiar case")
        expected[i] = target
    # The original archive has no answers for inherited fallbacks. Compare
    # every path that can change, without claiming absolute inherited scores.
    metrics = {key:dict(total=n, rerun=0, gains=0, losses=0) for key,n in SIZES.items()}
    for i, answer in answers.items():
        key = ("reading" if i < SIZES["reading"] else
               "history_excluding_expanded" if i < split else "familiar")
        before, after = ((r["finish_reason"] == "stop" and r["answer"] == expected[i])
                         if i >= split else public_transfer.grade(cases[i], r["answer"])
                         for r in (rows[i][parent.KEY], answer))
        metrics[key]["rerun"] += 1
        metrics[key]["gains"] += after and not before
        metrics[key]["losses"] += before and not after
    return metrics


def read():
    record = json.loads(REPORT.read_text())
    if (any(record[k] != v for k,v in identity().items()) or record["totals"] != pilot.TOTALS
            or {k:v["total"] for k,v in record["integrated"].items()} != SIZES):
        raise ValueError("Changed retention record")
    return record


def main():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    pins = identity()
    fits = train.audit()
    records, manifest = data.read()
    dev = records["dev"]
    if manifest != fits["data"] or {k:len(v) for k,v in dev.items()} != dict(instruction=120, program=120):
        raise ValueError("Different development split")
    paths = {parent.BASE:(runtime.EXPORT/runtime.WEIGHTS, fits["identity"]["parent"])}
    for arm in data.ARMS:
        paths[arm] = (data.RUN/arm/runtime.WEIGHTS, fits["arms"][arm]["sha256"])
    tok = nano.Tokenizer()
    rows = pilot.retention_rows(tok)
    cases = next(c for k,c in previous.packets() if k == "retention")
    archive = previous.read("retention", cases, parent.checked())
    routes = previous.route_record(archive, "retention")
    correct, development = {}, {}
    planner = Planner("eco")
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        import mlx.nn as nn
        mx.set_default_device(mx.gpu)
        for key, (file, sha) in paths.items():
            planner.before_load()
            net = apple.language(file, sha)
            correct[key] = {k:pilot.measure(mx, net, group, planner) for k,group in rows.items()}
            development[key] = pilot.development(mx, nn, net, dev, tok, planner)
            del net
            print(key, {k:len(v) for k,v in correct[key].items()}, flush=True)
        planner.before_load()
        answers = replay(mx, trial.load(), tok, prompts(cases), routes, planner)
    changes = integrated(cases, archive, answers, nano13_retention.turns(tok))
    retention = compare(correct)
    if train.audit() != fits or identity() != pins:
        raise ValueError("Changed retention inputs")
    save(REPORT, dict(**pins, totals=pilot.TOTALS, retention=retention, development=development,
                      integrated=changes, header_digest=public.digest(answers)))
    print(json.dumps(dict(retention=retention, integrated=changes), indent=2))


if __name__ == "__main__":
    main()
