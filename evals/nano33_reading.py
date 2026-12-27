"""Compare two phrasings of each story, then replay the 3.2r reading archive."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from evals import nano32_confirm_read as prior, nano32_phrasing as familiar
from evals import nano33_blind as blind, nano33_reader as reader
from evals.nano30_reading import flatten
from evals.nano32_confirm_read import digest, public, public_worker, reading, save, scores, study, worker
from model.nano.data import BASE as STORAGE

BASE, KEY = reader.BASE, reader.KEY
MODELS = (KEY, BASE, *worker.PEERS)
STYLES = ("question_first", "passage_first")
REPORT = Path(__file__).with_suffix(".json")
FIRST = REPORT.with_name("nano33_reading_first.json")
RUN = STORAGE / "experiment33" / "reading"
HISTORY = (("confirm32", 80, "confirm32_original"), *prior.HISTORY)
ARCHIVE = "c0cb64b215d6a9462e3c98c763a7283eec0a3596faf35ce3c8b5068baa5aac6b"
PHRASING = "a30686f89f97d25384cf099a3140a5ad8b65aff29428239227cd11eaa366c356"


def check_rows(fresh, groups, prompts):
    old = groups["confirm32"] + prior.historical_rows(groups)
    if (len(fresh) != 160 or len(prompts) != 80 or worker.CAP != 32
            or any(len(groups[name]) != size for name, size, _ in HISTORY)
            or len(set(prompts) | {r["prompt"] for r in fresh + old}) != 648
            or len({r["passage"] for r in fresh}) != 60):
        raise ValueError("Repeated or incomplete reading inputs")
    for block in (fresh[:80], fresh[80:]):
        prior.check_packet(block, {name: groups[name] for name, _, _ in prior.HISTORY})
        if Counter((r["style"], r["position"]) for r in block) != {
                (s, p): 10 for s in STYLES for p in range(4)}:
            raise ValueError("Unbalanced crossover")
    for a, b in zip(fresh[:80], fresh[80:], strict=True):
        if (a["style"] == b["style"] or any(a[k] != b[k] for k in a.keys() - {"style", "prompt", "control"})
                or a["control"] == b["control"]):
            raise ValueError("Unmatched crossover story")


def inputs():
    from model.nano33 import prepare, runtime
    fresh = prepare.held()
    earlier, groups, previous, _ = prior.inputs()
    groups = dict(confirm32=earlier, **groups)
    prompts = familiar.prompts(earlier)
    check_rows(fresh, groups, prompts)
    old = json.loads(public_worker.verified(prior.REPORT, ARCHIVE))
    first = json.loads(public_worker.verified(prior.FIRST, old["first"]))
    phrasing = json.loads(public_worker.verified(familiar.REPORT, PHRASING))
    if (fresh != blind.rows() or previous != first["identity"]
            or first != {k: old[k] for k in ("identity", "runs", "models")}
            or first["models"][BASE] != {k: previous[k] for k in ("weights", "parent")}
            or phrasing["prompts"] != public.digest(prompts)):
        raise ValueError("Unmatched 3.2r control or changed admission")
    pin = runtime.verify()
    modules = (reader, blind, prior, familiar, prepare, runtime)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules), prepare.PIN, runtime.PIN,
             prepare.ROOT / "model/nano33/PLAN.md", prior.FIRST, prior.REPORT, familiar.REPORT]
    stamp = dict(candidate=KEY, base=first["models"][BASE], files=prepare.files(paths),
                 peers={k:first["models"][k] for k in worker.PEERS},
                 weights=pin["weights"], parent=pin["parent"], cap=worker.CAP,
                 tasks=public.digest((fresh, groups, prompts)), context=2048, decoding="greedy")
    return fresh, groups, prompts, stamp, old, phrasing


def validate(key, arm, size, stamp):
    if key not in MODELS or key != arm["model"] or stamp["candidate"] != KEY:
        raise ValueError("Unexpected reading model")
    if key in worker.PEERS:
        study.validate(key, arm, size)
        if arm["identity"] != stamp["peers"][key] or any(
                arm["identity"][k] != stamp[k] for k in ("context", "decoding")) or (
                arm["identity"]["max_tokens"] != stamp["cap"]):
            raise ValueError("Changed peer protocol")
    else:
        # The earlier validator checks Nano identity, indices, stop markers and budget.
        reading.validate(reading.KEY, dict(arm, model=reading.KEY), size, stamp if key == KEY else stamp["base"])


def collect_arm(key, rows, prompts, stamp, first):
    packet = study.unlabeled(rows) + [dict(prompt=q) for q in prompts]
    identity = dict(stamp=stamp, model=key, inputs=public.digest(packet))
    path = RUN / (key + ".json")
    if first is None and not path.exists():
        print("Collecting", key, len(packet), flush=True)
        if key in worker.PEERS:
            arm = study.invoke(key, packet)
        else:
            proc = subprocess.run([sys.executable, "-IB", reader.__file__, key], check=True,
                                  input=json.dumps(packet), text=True, stdout=subprocess.PIPE, timeout=2400)
            arm = json.loads(proc.stdout)
        validate(key, arm, len(packet), stamp)
        save(path, dict(identity=identity, arm=arm))
    sha = digest(path) if first is None else first["runs"][key]
    item = json.loads(public_worker.verified(path, sha))
    if item["identity"] != identity:
        raise ValueError("Changed reading packet")
    validate(key, item["arm"], len(packet), stamp)
    return sha, item["arm"]


def transition(hits):
    """Use one row per question and resample the two questions of each story together."""
    delta = [b-a for a, b in zip(hits[BASE], hits[KEY], strict=True)]

    def report(values, pairs=False):
        sample = [x for v in values for x in (v, v)] if pairs else values
        return dict(gains=values.count(1), losses=values.count(-1),
                    lost_indices=[i for i, v in enumerate(values, 1) if v < 0],
                    delta_pp=round(100 * sum(values) / len(values), 2),
                    ci95_pp=scores.paired_interval(sample))

    def complete(key, i):
        return hits[key][i] * hits[key][i+1]
    pair_delta = [complete(KEY, i) - complete(BASE, i) for i in range(0, len(delta), 2)]
    return dict(**report(delta), pairs=report(pair_delta, True))


def summary(hits):
    return {k: dict(correct=sum(v), both=sum(x*y for x, y in zip(v[::2], v[1::2], strict=True)))
            for k, v in hits.items()}


def evaluate(rows, arms, *, detailed=False):
    """Preserve old scoring conventions, including the no-passage ranking control."""
    results = {}
    predictions = {key: [scores.predictions(r, v) for r, v in zip(rows, values, strict=True)]
                   for key, values in arms.items()}
    for key, values in predictions.items():
        result = scores.summarize(values)
        if detailed:
            for field in ("skill", "change", "style"):
                result[field] = {name: scores.summarize([v for r, v in zip(rows, values, strict=True)
                                                         if r[field] == name])
                                 for name in sorted({r[field] for r in rows})}
        results[key] = result
    changes = {}
    for method in ("exact", "ranked"):
        hits = {key: scores.outcomes(values, method) for key, values in predictions.items()}
        changes[method] = transition(hits)
        if detailed:
            for field in ("skill", "change", "style"):
                for name in results[KEY][field]:
                    group = {key: [hit for r, hit in zip(rows, values, strict=True) if r[field] == name]
                             for key, values in hits.items()}
                    changes.setdefault(field, {}).setdefault(name, {})[method] = transition(group)
    return dict(results=results, changes=changes)


def by_style(rows, arms):
    """Align each story to each style before counting successes shared across wordings."""
    styles = {}
    paired = {}
    for style in STYLES:
        indices = [i if r["style"] == style else i+80 for i, r in enumerate(rows[:80])]
        block = [rows[i] for i in indices]
        responses = {k: [values[i] for i in indices] for k, values in arms.items()}
        styles[style] = evaluate(block, responses)
        paired[style] = {k: [scores.predictions(r, v) for r, v in zip(block, values, strict=True)]
                         for k, values in responses.items()}
    results = {k: dict(total=80) for k in arms}
    changes = {}
    for method in ("exact", "ranked"):
        hits = {}
        for key in arms:
            a,b = (scores.outcomes(paired[style][key], method) for style in STYLES)
            hits[key] = [x*y for x,y in zip(a,b,strict=True)]
        for key, result in summary(hits).items():
            results[key][method] = result
        changes[method] = transition(hits)
    return styles, dict(results=results, changes=changes)


def familiar_scores(rows, baseline, answers, reference):
    hits = {k: [int(text.strip() == r["expected"]) for r, text in zip(rows, values, strict=True)]
            for k, values in ((BASE, baseline), (KEY, answers))}
    results = {k: dict(total=80, exact=v) for k,v in summary(hits).items()}
    if (results[BASE]["exact"] != dict(correct=reference["familiar"], both=reference["familiar_pairs"])):
        raise ValueError("Historic phrasing answers changed")
    return dict(results=results, changes=dict(exact=transition(hits)))


def retained(groups, before, after, old):
    """Recheck every prior convention. Only the primary boundary counts toward the 408."""
    history, combined = {}, {BASE: [], KEY: []}
    offset = 0
    for name, size, alternate in HISTORY:
        rows = groups[name]
        for field, boundary in ((name, "spaced" if alternate else "original"), (alternate, "original")):
            if field is None:
                continue
            reference = (old["fresh" if field == name else "original_boundary"] if name == "confirm32"
                         else old["history"][field])
            responses = {k: flatten(values[offset:offset+size], boundary)
                         for k, values in ((BASE, before), (KEY, after))}
            result = evaluate(rows, responses)
            prior_result = reference["results"][reading.KEY]
            if any(prior_result[k] != v for k, v in result["results"][BASE].items()):
                raise ValueError("Prior 3.2r reading scores changed")
            history[field] = result
            if field == name:
                for key, values in responses.items():
                    combined[key].extend(values)
        offset += size
    return history, evaluate(groups["confirm32"] + prior.historical_rows(groups), combined)


def reconcile(fresh, groups, arms, old, past, familiar_answers, phrasing):
    if (set(arms) != set(MODELS) or len(past) != 408 or
            any(len(v) != (648 if k == KEY else 160) for k, v in arms.items())):
        raise ValueError("Incomplete reading comparison")
    primary = {k: flatten(v[:160], "spaced") if k in (BASE, KEY) else v for k, v in arms.items()}
    original = {k: flatten(arms[k][:160], "original") for k in (BASE, KEY)}
    result = {}
    for start, name in ((0, "fresh"), (80, "crossover")):
        section = slice(start, start+80)
        result[name] = evaluate(fresh[section], {k: v[section] for k,v in primary.items()}, detailed=True)
        result["original_boundary" if start == 0 else "crossover_original"] = evaluate(
            fresh[section], {k: v[section] for k,v in original.items()})
    result["styles"], result["both"] = by_style(fresh, primary)
    result["history"], result["retained"] = retained(groups, past, arms[KEY][160:568], old)
    result["phrasing"] = familiar_scores(groups["confirm32"], familiar_answers,
                                         [r["answer"] for r in arms[KEY][568:]], phrasing["scores"][BASE])
    return result


def run(collect=False):
    if collect:
        if REPORT.exists():
            raise FileExistsError(REPORT)
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    fresh, groups, prompts, stamp, old, phrasing = inputs()
    expected = None if collect else json.loads(REPORT.read_text())
    if collect:
        first = json.loads(FIRST.read_text()) if FIRST.exists() else None
    else:
        first = json.loads(public_worker.verified(FIRST, expected["first"]))
    if first is not None and (first["identity"] != stamp or set(first["runs"]) != set(MODELS)):
        raise ValueError("Changed first-response seal")
    history = groups["confirm32"] + prior.historical_rows(groups)
    _, past = prior.collect_arm(BASE, history, old["identity"], old)
    previous = json.loads(public_worker.verified(familiar.PRIVATE, phrasing["responses"]))
    if previous["inputs"] != {k: phrasing[k] for k in ("files", "prompts")}:
        raise ValueError("Unmatched familiar prompts")
    runs, models, arms = {}, {}, {}
    for key in MODELS:
        rows = fresh + history if key == KEY else fresh
        runs[key], arm = collect_arm(key, rows, prompts if key == KEY else [], stamp, first)
        models[key], arms[key] = arm["identity"], arm["rows"]
    seal = dict(identity=stamp, runs=runs, models=models)
    if first is None:
        save(FIRST, seal)
    if json.loads(FIRST.read_text()) != seal:
        raise ValueError("Changed first reading answers")
    result = dict(**seal, first=digest(FIRST), **reconcile(
        fresh, groups, arms, old, past["rows"], previous["answers"][BASE], phrasing))
    if inputs()[3] != stamp or digest(FIRST) != result["first"]:
        raise ValueError("Changed scoring inputs")
    if collect:
        save(REPORT, result)
        expected = json.loads(REPORT.read_text())
    if expected != result:
        raise ValueError("Changed reading comparison")
    for name, group in (("fresh", result["fresh"]), ("crossover", result["crossover"]),
                        *result["styles"].items(), ("both", result["both"]),
                        ("retained", result["retained"]), ("phrasing", result["phrasing"])):
        print(name, "exact/complete pairs", {k: (v["exact"]["correct"],v["exact"]["both"])
                                             for k,v in group["results"].items()})
        print("Changes", group["changes"]["exact"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="collect and seal standalone reading responses")
    run(parser.parse_args().collect)
