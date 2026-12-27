"""Freeze the four controls before grading independent Nano 3.5 reading responses."""
import argparse
import json
from pathlib import Path

import numpy as np

from evals import nano35_reader as reader
from evals.nano35_reader import (BASE, KEY, MODELS, HISTORY, CONTROLS, archive, blind, check_rows,
                                 digest, files, historical_rows, public_worker, save)
from evals.nano33_reading import STYLES, flatten, scores

REPORT = Path(__file__).with_suffix(".json")
FIRST = REPORT.with_name("nano35_reading_first.json")
REFERENCE = dict(primary34="fresh", primary34_original="original_boundary",
                 crossover34="crossover", crossover34_original="crossover_original")
# Retain real model names on disk, translating solely for shared scoring functions.
scoring = archive.archive
SLOTS = {KEY: scoring.KEY, BASE: scoring.BASE}


def slots(arms):
    return {SLOTS.get(k, k): v for k, v in arms.items()}


def restore(block):
    names = {slot: key for key, slot in SLOTS.items()}
    return dict(block, results={names.get(k, k): v for k, v in block["results"].items()})


def evaluate(rows, arms, detailed=False):
    return restore(scoring.evaluate(rows, slots(arms), detailed=detailed))


def by_style(rows, arms):
    styles, both = scoring.by_style(rows, slots(arms))
    return {name: restore(block) for name, block in styles.items()}, restore(both)


def retention_interval(values):
    """Bootstrap whole stories within cohort, joining both 3.4 and both 3.3 wordings."""
    if len(values) != reader.PREVIOUS:
        raise ValueError("Incomplete reading history")
    pairs = np.asarray(values, dtype=float).reshape(-1, 2).sum(axis=1)
    rng = np.random.default_rng(29041)
    draws = np.zeros(10000)
    for group in (pairs[:40]+pairs[40:80], pairs[80:120]+pairs[120:160], pairs[160:]):
        draws += rng.choice(group, size=(len(draws), len(group))).sum(axis=1)
    return [round(float(x), 2) for x in np.percentile(draws*100/len(values), [2.5, 97.5])]


def combined(rows, arms):
    result = evaluate(rows, arms)
    hits = {}
    for key, values in arms.items():
        predictions = [scores.predictions(r, v) for r, v in zip(rows, values, strict=True)]
        summary = result["results"][key]
        hits[key] = {}
        for method in ("exact", "ranked", "no_passage", "adjusted"):
            right = scores.outcomes(predictions, method)
            hits[key][method] = np.asarray(right)
            summary[method]["ci95_pct"] = retention_interval(right)
        summary["passage"]["ci95_pp"] = retention_interval(hits[key]["ranked"]-hits[key]["no_passage"])
    for method, delta in result["changes"].items():
        a, b = (hits[k][method] for k in (BASE, KEY))
        delta["ci95_pp"] = retention_interval(b-a)
        pairs = b[::2]*b[1::2] - a[::2]*a[1::2]
        delta["pairs"]["ci95_pp"] = retention_interval(np.repeat(pairs, 2))
    return result


def retained(groups, before, after, old):
    history, all_rows = {}, {BASE: [], KEY: []}
    start = 0
    for name, size, alternate in HISTORY:
        for field, boundary in ((name, "spaced" if alternate else "original"), (alternate, "original")):
            if field is None:
                continue
            reference = old[REFERENCE[field]] if field in REFERENCE else old["history"][field]
            responses = {k: flatten(values[start:start+size], boundary)
                         for k, values in ((BASE, before), (KEY, after))}
            result = evaluate(groups[name], responses)
            if any(reference["results"][BASE][k] != v for k, v in result["results"][BASE].items()):
                raise ValueError("Changed historical reading scores")
            history[field] = result
            if field == name:
                for key, values in responses.items():
                    all_rows[key].extend(values)
        start += size
    rows = historical_rows(groups)
    result = dict(history=history, retained=combined(rows, all_rows))
    for i, (name, prior) in enumerate((("previous_both", "both"), ("previous_both33", "previous_both"))):
        part = slice(i*160, (i+1)*160)
        _, both = by_style(rows[part], {k:v[part] for k,v in all_rows.items()})
        if both["results"][BASE] != old[prior]["results"][BASE]:
            raise ValueError("Unmatched historical crossover")
        result[name] = both
    return result


def reconcile(fresh, groups, arms, old, past):
    if (set(arms) != set(MODELS) or len(past) != reader.PREVIOUS + reader.PROMPTS or any(
            len(v) != reader.FRESH + (len(past) if k == KEY else 0) for k, v in arms.items())):
        raise ValueError("Incomplete reading comparison")
    primary = {k: flatten(v[:160], "spaced") if k in (BASE, KEY) else v for k, v in arms.items()}
    original = {k: flatten(arms[k][:160], "original") for k in (BASE, KEY)}
    result = {}
    for start, name in ((0, "fresh"), (80, "crossover")):
        section = slice(start, start+80)
        result[name] = evaluate(fresh[section], {k: v[section] for k, v in primary.items()}, detailed=True)
        result["original_boundary" if start == 0 else "crossover_original"] = evaluate(
            fresh[section], {k: v[section] for k, v in original.items()})
    result["styles"], result["both"] = by_style(fresh, primary)
    current = arms[KEY][reader.FRESH:]
    result.update(retained(groups, past[:reader.PREVIOUS], current[:reader.PREVIOUS], old))
    reference = old["phrasing"]["results"][BASE]["exact"]
    previous, answers = ([v["answer"] for v in data[reader.PREVIOUS:]] for data in (past, current))
    result["phrasing"] = restore(scoring.familiar_scores(
        groups["confirm32"], previous, answers,
        dict(familiar=reference["correct"], familiar_pairs=reference["both"])))
    return result


def collect_controls():
    fresh, _, _, identity, _ = reader.control_inputs()
    reader.controls(fresh, identity, collect=True)
    print("Sealed controls", digest(CONTROLS))


def candidate_stamp(identity):
    from model.nano35 import runtime, prepare
    pin = runtime.verify()
    if pin["parent"] != identity["base"]["weights"]:
        raise ValueError("Expected the original Nano 3.4 parent")
    sources = [Path(__file__), Path(scoring.__file__), Path(scores.__file__), Path(runtime.__file__),
               runtime.PIN, prepare.PLAN, prepare.PIN, CONTROLS]
    return dict(identity, files={**identity["files"], **files(sources)},
                weights=pin["weights"], parent=pin["parent"])


def run(collect=False):
    if collect and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if collect else json.loads(REPORT.read_text())
    if collect:
        first = json.loads(FIRST.read_text()) if FIRST.exists() else None
    else:
        first = json.loads(public_worker.verified(FIRST, expected["first"]))
    fresh, groups, prompts, identity, old = reader.control_inputs()
    stamp = candidate_stamp(identity)
    if first is not None and (first["identity"] != stamp or set(first["runs"]) != set(MODELS)
                              or set(first["models"]) != set(MODELS)):
        raise ValueError("Changed first-response seal")
    control, arms = reader.controls(fresh, identity)
    history = historical_rows(groups)
    _, past = archive.collect_arm(BASE, history, prompts, old["identity"], old)
    sha, arm = reader.collect_arm(KEY, fresh + history, prompts, stamp, first)
    arms[KEY] = arm["rows"]
    seal = dict(identity=stamp, runs={**control["runs"], KEY:sha},
                models={**control["models"], KEY:arm["identity"]})
    if first is None:
        save(FIRST, seal)
    if json.loads(FIRST.read_text()) != seal:
        raise ValueError("Changed first reading answers")
    result = dict(**seal, first=digest(FIRST), **reconcile(fresh, groups, arms, old, past["rows"]))
    if candidate_stamp(reader.control_inputs()[3]) != stamp or digest(FIRST) != result["first"]:
        raise ValueError("Changed scoring inputs")
    if collect:
        save(REPORT, result)
        expected = json.loads(REPORT.read_text())
    if expected != result:
        raise ValueError("Changed reading comparison")
    print("Verified reading", digest(REPORT))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--controls", action="store_true", help="seal 3.4 and the three external controls")
    mode.add_argument("--collect", action="store_true", help="collect 3.5 and grade with the sealed controls")
    args = parser.parse_args()
    if args.controls:
        collect_controls()
    else:
        run(args.collect)
