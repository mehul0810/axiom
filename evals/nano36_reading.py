"""Read the independent stories, test missing evidence and replay earlier reading results."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from evals import nano33_reading as scorer, nano36_controls as controls
from evals.nano36_controls import (BASE, KEY, MODELS, PEERS, digest, files, old, public, public_worker, save)
from evals.nano33_reading import flatten, scores, STYLES

REPORT = Path(__file__).with_suffix(".json")
FIRST = REPORT.with_name("nano36_reading_first.json")
HISTORY = (("primary35", 80, "primary35_original"), ("crossover35", 80, "crossover35_original"),
           *old.HISTORY)
REFERENCE = dict(primary35="fresh", primary35_original="original_boundary",
                 crossover35="crossover", crossover35_original="crossover_original")
CROSSOVERS = (("previous_both", "both"), ("previous_both34", "previous_both"),
              ("previous_both33", "previous_both33"))
PREVIOUS = sum(n for _, n, _ in HISTORY)
PAIR = (BASE, KEY)
SLOTS = {BASE: scorer.BASE, KEY: scorer.KEY}


def slots(arms):
    if set(arms) not in (set(MODELS), set(PAIR)):
        raise ValueError("Unexpected model comparison")
    return {SLOTS.get(k, k): v for k, v in arms.items()}


def restore(block):
    names = {slot: k for k, slot in SLOTS.items()}
    return dict(block, results={names.get(k, k): v for k, v in block["results"].items()})


def evaluate(rows, arms, detailed=False):
    return restore(scorer.evaluate(rows, slots(arms), detailed=detailed))


def by_style(rows, arms):
    styles, both = scorer.by_style(rows, slots(arms))
    return {name: restore(block) for name, block in styles.items()}, restore(both)


def abstention(extra, outputs):
    """One observation per story for each of the two conditions and their joint success."""
    if (len(extra) != 80 or set(outputs) != set(MODELS)
            or any((answer == "unknown") != bool(i%2) for i, (_, answer) in enumerate(extra))):
        raise ValueError("Incomplete abstention cohort")
    results, hits = {}, {}
    for name, rows in outputs.items():
        right = [int(row["answer"].strip() == target)
                 for (_, target), row in zip(extra, rows, strict=True)]
        a, b = right[::2], right[1::2]
        hits[name] = dict(answerable=a, unknown=b, both=[x*y for x,y in zip(a, b, strict=True)])
        results[name] = dict(total=len(a), **{k:sum(v) for k,v in hits[name].items()})
    changes = {}
    for field in hits[KEY]:
        # Duplicate each story's one decision to use the shared two-row bootstrap.
        values = {k:[x for hit in v[field] for x in (hit,hit)] for k,v in hits.items()}
        changes[field] = scorer.transition(slots(values))["pairs"]
    return dict(results=results, changes=changes)


def interval(values):
    """Resample intact stories, keeping both wordings together in the three crossover panels."""
    if len(values) != PREVIOUS:
        raise ValueError("Incomplete historical measurements")
    pairs = np.asarray(values, dtype=float).reshape(-1, 2).sum(axis=1)
    size = len(CROSSOVERS)*80
    groups = list(pairs[:size].reshape(-1, 2, 40).sum(axis=1))
    rng = np.random.default_rng(29041)
    draws = np.zeros(10000)
    for group in (*groups, pairs[size:]):
        draws += rng.choice(group, size=(len(draws), len(group))).sum(axis=1)
    return [round(float(x), 2) for x in np.percentile(draws*100/len(values), [2.5, 97.5])]


def combined(rows, arms):
    result = evaluate(rows, arms)
    hits = {}
    for key, values in arms.items():
        predictions = [scores.predictions(r,v) for r,v in zip(rows, values, strict=True)]
        block = result["results"][key]
        hits[key] = {}
        for method in ("exact", "ranked", "no_passage", "adjusted"):
            right = np.asarray(scores.outcomes(predictions, method))
            block[method]["ci95_pct"] = interval(right)
            hits[key][method] = right
        block["passage"]["ci95_pp"] = interval(hits[key]["ranked"] - hits[key]["no_passage"])
    for method, delta in result["changes"].items():
        a,b = (hits[k][method] for k in PAIR)
        delta["ci95_pp"] = interval(b-a)
        pairs = b[::2]*b[1::2] - a[::2]*a[1::2]
        delta["pairs"]["ci95_pp"] = interval(np.repeat(pairs, 2))
    return result


def retained(groups, past, candidate, prior):
    if (len(past) != PREVIOUS+80 or len(candidate) != len(past)
            or set(groups) != {name for name,_,_ in HISTORY}):
        raise ValueError("Incomplete reading archive")
    history, lost = {}, {}
    arms = {BASE:[], KEY:[]}
    rows = []

    def check(field, result, reference):
        baseline = result["results"][BASE]
        if any(reference["results"][BASE][k] != v for k,v in baseline.items()):
            raise ValueError("Different baseline scores for "+field)
        for method, delta in result["changes"].items():
            lost[field+"_"+method] = delta["losses"]

    for name,n,alternate in HISTORY:
        if len(groups[name]) != n:
            raise ValueError("Incorrect reading cohort size")
        section = slice(len(rows), len(rows)+n)
        for field, boundary in ((name, "spaced" if alternate else "original"), (alternate, "original")):
            if field is None:
                continue
            values = {k:flatten(data[section], boundary) for k,data in ((BASE,past), (KEY,candidate))}
            reference = prior[REFERENCE[field]] if field in REFERENCE else prior["history"][field]
            history[field] = evaluate(groups[name], values)
            check(field, history[field], reference)
            if field == name:
                for k in PAIR:
                    arms[k].extend(values[k])
        rows.extend(groups[name])
    result = dict(history=history, retained=combined(rows, arms), lost=lost)
    for i, (name, ref) in enumerate(CROSSOVERS):
        part = slice(i*160, (i+1)*160)
        _, both = by_style(rows[part], {k:v[part] for k,v in arms.items()})
        check(name, both, prior[ref])
        result[name] = both
    reference = prior["phrasing"]["results"][BASE]["exact"]
    previous, current = ([r["answer"] for r in v[PREVIOUS:]] for v in (past, candidate))
    phrasing = scorer.familiar_scores(groups["confirm32"], previous, current,
                                     dict(familiar=reference["correct"], familiar_pairs=reference["both"]))
    result["phrasing"] = restore(phrasing)
    lost["phrasing"] = phrasing["changes"]["exact"]["losses"]
    return result


def comparison(fresh, extra, arms):
    if len(fresh) != 160 or set(arms) != set(MODELS) or any(len(v) != 240 for v in arms.values()):
        raise ValueError("Incomplete fresh results")
    primary = {k:flatten(v[:160],"spaced") for k,v in arms.items()}
    original = {k:flatten(arms[k][:160],"original") for k in PAIR}
    result = dict(abstention=abstention(extra, {k:v[160:] for k,v in arms.items()}))
    for start, name, second in ((0,"fresh","original_boundary"), (80,"crossover","crossover_original")):
        section = slice(start, start+80)
        result[name] = evaluate(fresh[section], {k:v[section] for k,v in primary.items()}, True)
        result[second] = evaluate(fresh[section], {k:v[section] for k,v in original.items()})
    result["styles"], result["both"] = by_style(fresh, primary)
    return result


def archive():
    """Read the actual parent answers, bound to the 3.5 model, packet and earlier scorer."""
    report = json.loads(public_worker.verified(old.REPORT, controls.PRIOR))
    first = controls.previous()
    earlier, previous, prompts, stamp, _ = old.reader.control_inputs()
    groups = dict(primary35=earlier[:80], crossover35=earlier[80:], **previous)
    history = [r for name,_,_ in HISTORY for r in groups[name]]
    if (first["identity"] != old.candidate_stamp(stamp) or len(history) != PREVIOUS
            or any(len(groups[name]) != n for name,n,_ in HISTORY) or len(prompts) != 80):
        raise ValueError("Different parent reading task")
    _, arm = old.reader.collect_arm(BASE, history, prompts, first["identity"], first)
    if arm["identity"] != first["models"][BASE] or len(arm["rows"]) != PREVIOUS+80:
        raise ValueError("Wrong historical answers")
    return groups, history, prompts, arm["rows"], report


def identity():
    from model.nano36 import prepare, runtime
    seal = json.loads(controls.PIN.read_text())
    if seal["identity"] != controls.stamp():
        raise ValueError("Control inputs changed")
    models = seal["identity"]["models"]
    check_runs(seal["runs"], (BASE,*PEERS))
    pin = runtime.verify()
    if pin["parent"] != models[BASE]["weights"]:
        raise ValueError("Different 3.5 parent")
    paths = [Path(m.__file__) for m in (controls, scorer, scores, old, old.reader, runtime)]
    stamp = files([Path(__file__), *paths, controls.PIN, runtime.PIN, prepare.PLAN, prepare.PIN,
                   old.REPORT, old.FIRST])
    return dict(candidate=KEY, baseline=BASE, files=stamp,
                models={**models, KEY:{k:pin[k] for k in ("weights","parent")}},
                controls=seal["runs"])


def check_runs(runs, names):
    if set(runs) != set(names) or any(not isinstance(v,str) or not re.fullmatch("[0-9a-f]{64}",v)
                                      for v in runs.values()):
        raise ValueError("Invalid answer seals")


def collect_candidate(current, history, prompts, first):
    # Separate the unranked historical prompts to stay below the 1,200 row worker limit.
    packets = dict(reading=controls.public_rows()+old.reader.study.unlabeled(history),
                   phrasing=[dict(prompt=q) for q in prompts])
    if (len(packets["reading"]) != 240+PREVIOUS or len(prompts) != 80
            or len({r["prompt"] for block in packets.values() for r in block}) != 240+PREVIOUS+80):
        raise ValueError("Repeated or missing comparison input")
    if first is not None:
        check_runs(first["runs"], packets)
        if first != dict(current, runs=first["runs"]):
            raise ValueError("Different first response inputs")
    runs, answers = {}, []
    for label, rows in packets.items():
        sha = first["runs"][label] if first is not None else None
        runs[label], result = controls.arm(label+"-"+KEY, KEY, rows, current["models"][KEY], sha)
        answers.extend(result)
    check_runs(runs, packets)
    return dict(current, runs=runs), answers


def run(collect=False):
    if collect and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if collect else json.loads(REPORT.read_text())
    if collect:
        first = json.loads(FIRST.read_text()) if FIRST.exists() else None
    else:
        first = json.loads(public_worker.verified(FIRST, expected["first"]))
    current = identity()
    arms = controls.controls()
    groups, history, prompts, past, prior = archive()
    fresh, extra = controls.questions()
    if {r["passage"] for r in history} & {r["passage"] for r in fresh}:
        raise ValueError("Reused historical passage")
    seal, candidate = collect_candidate(current, history, prompts, first)
    if current != identity():
        raise ValueError("Changed inputs during comparison")
    if first is None:
        save(FIRST, seal)
    if json.loads(FIRST.read_text()) != seal:
        raise ValueError("Changed first answers")
    arms[KEY] = candidate[:240]
    result = dict(**seal, first=digest(FIRST), **comparison(fresh,extra,arms),
                  **retained(groups, past, candidate[240:], prior))
    if current != identity() or result["first"] != digest(FIRST):
        raise ValueError("Changed scoring inputs")
    if collect:
        save(REPORT, result)
        expected = json.loads(REPORT.read_text())
    if result != expected:
        raise ValueError("Changed reading comparison")
    print("Verified reading", digest(REPORT))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    run(parser.parse_args().collect)
