"""Extra post-fit retention checks on 2.1 development and earlier Python rewrites."""
import json
from pathlib import Path

from axiom_resources import Planner, model_session
from evals import nano20_language as exact, nano21_language as prior, nano21_rephrase as review
from evals import nano21_collect, nano22_controls, public
from evals.nano12_controls import save
from model.nano import __main__ as nano
from model.nano11.sources import digest, normal
from model.nano15 import protection
from model.nano16.language import delta
from model.nano21 import runtime
from model.nano22 import balanced_runtime as trial, balanced_train as train

REPORT = Path(__file__).with_suffix(".json")
DEV = dict(instruction=128, program=128, reasoning=64, tool=64)
REVIEW = dict(original=29, changed=29)
SIZES = dict(raw={**DEV, **REVIEW}, integrated=REVIEW)


def identity():
    paths = [Path(m.__file__) for m in (exact, prior, review, trial, protection, nano21_collect)]
    paths += [Path(__file__), train.PIN, runtime.PIN, prior.REPORT, review.OUTPUT]
    return {p.name: digest(p) for p in paths}


def baseline():
    previous = json.loads(prior.REPORT.read_text())
    checks = json.loads(review.OUTPUT.read_text())
    if (checks["source"] != digest(Path(review.__file__)) or checks["candidate"] != digest(runtime.PIN)
            or checks["max_tokens"] != review.CAP or checks["pairs"] != 29
            or previous["source"] != digest(Path(prior.__file__))
            or previous["weights"] != json.loads(runtime.PIN.read_text())["weights"]):
        raise ValueError("Different prior model or comparison protocol")
    dev = previous["development"]["revised"]
    return {mode: {k: (dev[k]["exact"][k] if k in DEV else checks["scores"][label][k])
                   for k in SIZES[mode]} for mode, label in (("raw", "2.1-lm"), ("integrated", "2.1"))}


def disjoint(prompts, excluded):
    seen = {normal(q) for q in excluded}
    for prompt in prompts:
        q = normal(prompt)
        if q in seen:
            raise ValueError("Previous prompt would be double-counted")
        seen.add(q)


def packets(tok):
    dev = prior.validation_split(runtime.verify())
    rows = {k: prior.earlier([("earlier", q, a) for kind,q,a in dev if kind == k], tok) for k in DEV}
    if {k: len(v) for k,v in rows.items()} != DEV:
        raise ValueError("Missing 2.1 development records")
    path = review.prepare.DATA/"dev.json"
    checks = json.loads(review.OUTPUT.read_text())
    pairs = review.pairs(json.loads(path.read_bytes()))
    if digest(path) != checks["dev"] or public.digest(pairs) != checks["packet"]:
        raise ValueError("Changed original requests or rewrites")
    # The 384 'earlier' rows and all familiar prompts are already covered.
    excluded = [q for k,q,_ in dev if k == "earlier"]
    excluded += [c["prompt"] for _, group in nano21_collect.packets() for c in group]
    excluded += [c["prompt"] for c in nano22_controls.packet()]
    disjoint([q for k,q,_ in dev if k in DEV] + [q for l,r,_ in pairs for q in (l,r)], excluded)
    return rows, pairs


def measure(mx, planner, tok, model, rows, pairs):
    hits = {mode: {k: [] for k in sizes} for mode, sizes in SIZES.items()}
    for k, group in rows.items():
        hits["raw"][k] = sorted(exact.measure(mx, model.language, group, planner))
    for i, (left, right, expected) in enumerate(pairs):
        for key, prompt in (("original", left), ("changed", right)):
            if planner(review.CAP).check().max_tokens < review.CAP:
                raise RuntimeError("Incomplete review budget")
            ids = nano.prompt_ids(tok, prompt, review.CAP)
            for mode in SIZES:
                answer, stop, _, _ = runtime.generate_counted(mx, model, tok, ids, review.CAP, raw=mode=="raw")
                if stop and answer == expected:
                    hits[mode][key].append(i)
    return hits


def compare(before, after):
    expected = baseline()
    for run in (before, after):
        if {m: set(values) for m,values in run.items()} != {m:set(keys) for m,keys in SIZES.items()}:
            raise ValueError("Missing prior skill")
        for mode, sizes in SIZES.items():
            for k, n in sizes.items():
                ids = run[mode][k]
                if any(type(i) != int or not 0 <= i < n for i in ids) or ids != sorted(set(ids)):
                    raise ValueError("Duplicate or invalid prior item")
                if len(before[mode][k]) != expected[mode][k]:
                    raise ValueError("Cannot reproduce 2.1 successes")
    return {m: {k: delta(set(before[m][k]), set(after[m][k])) for k in keys} for m,keys in SIZES.items()}


def read():
    record = json.loads(REPORT.read_text())
    if record["evidence"] != identity() or public.digest(record["items"]) != record["items_sha256"]:
        raise ValueError("Changed prior evidence")
    result = compare(**record["items"])
    if any(record[k] != v for k,v in result.items()):
        raise ValueError("Inconsistent prior result")
    return record


def main():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    evidence = identity()
    train.audit()
    tok = nano.Tokenizer()
    rows, pairs = packets(tok)
    planner = Planner("eco")
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        before = measure(mx, planner, tok, runtime.load(), rows, pairs)
        planner.before_load()
        after = measure(mx, planner, tok, trial.load(), rows, pairs)
    result = compare(before, after)
    if identity() != evidence:
        raise ValueError("Prior sources changed during measurement")
    items = dict(before=before, after=after)
    save(REPORT, dict(evidence=evidence, items=items, items_sha256=public.digest(items), **result))
    read()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
