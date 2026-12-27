"""Measure fresh paired reading, then compare all earlier first answers with 3.3."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from evals import nano33_reading as archive, nano34_blind as blind, nano34_reader as reader
from evals.nano33_reading import STYLES, digest, flatten, public, public_worker, save, scores, study, worker
from model.nano.data import BASE as STORAGE

BASE, KEY = reader.BASE, reader.KEY
MODELS = (KEY, BASE, *worker.PEERS)
REPORT = Path(__file__).with_suffix(".json")
FIRST = REPORT.with_name("nano34_reading_first.json")
RUN = STORAGE / "experiment34" / "reading"
HISTORY = (("primary33", 80, "primary33_original"),
           ("crossover33", 80, "crossover33_original"), *archive.HISTORY)
ARCHIVE = "cece3ab56083f5ba20481d7171aa04080bea94880f0f640cb7a76d3d80b64040"
REFERENCE = dict(primary33="fresh", primary33_original="original_boundary",
                 crossover33="crossover", crossover33_original="crossover_original")
SLOTS = {KEY: archive.KEY, BASE: archive.BASE}


def historical_rows(groups):
    return [row for name, _, _ in HISTORY for row in groups[name]]


def check_rows(fresh, groups, prompts):
    archive.check_rows(fresh, groups, prompts)
    old = historical_rows(groups)
    if (len(old) != reader.PREVIOUS or len(fresh) != reader.FRESH or len(prompts) != reader.PROMPTS
            or any(len(groups[name]) != n for name, n, _ in HISTORY)
            or len(set(prompts) | {r["prompt"] for r in fresh + old}) != len(prompts)+len(old)+len(fresh)
            or {r["passage"] for r in fresh}.intersection(r["passage"] for r in old)):
        raise ValueError("Incomplete or repeated reading prompts or passages")


def inputs():
    from model.nano34 import prepare, runtime
    fresh = prepare.held()
    earlier, previous, prompts, stamp, _, _ = archive.inputs()
    groups = dict(primary33=earlier[:80], crossover33=earlier[80:], **previous)
    check_rows(fresh, groups, prompts)
    old = json.loads(public_worker.verified(archive.REPORT, ARCHIVE))
    first = json.loads(public_worker.verified(archive.FIRST, old["first"]))
    if (fresh != blind.rows() or first["identity"] != stamp
            or first != {k: old[k] for k in ("identity", "runs", "models")}
            or first["models"][BASE] != {k: stamp[k] for k in ("weights", "parent")}):
        raise ValueError("Changed 3.3 controls or held-out packet")
    pin = runtime.verify()
    paths = [Path(__file__), Path(reader.__file__), Path(blind.__file__), Path(archive.__file__),
             Path(prepare.__file__), Path(runtime.__file__), prepare.PIN, prepare.PLAN, runtime.PIN,
             archive.FIRST, archive.REPORT]
    identity = dict(candidate=KEY, base=first["models"][BASE], files=prepare.files(paths),
                    peers={k:first["models"][k] for k in worker.PEERS},
                    weights=pin["weights"], parent=pin["parent"], cap=worker.CAP,
                    tasks=public.digest((fresh, groups, prompts)), context=2048, decoding="greedy")
    return fresh, groups, prompts, identity, old


def validate(key, arm, size, stamp):
    if key not in MODELS or key != arm["model"] or stamp["candidate"] != KEY:
        raise ValueError("Unexpected reading checkpoint")
    # The frozen validator uses the 3.3 names to distinguish model roles.
    slot = SLOTS.get(key, key)
    archive.validate(slot, dict(arm, model=slot), size, dict(stamp, candidate=archive.KEY))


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


def slots(arms):
    return {SLOTS.get(k, k): v for k, v in arms.items()}


def restore(block):
    names = {slot: key for key, slot in SLOTS.items()}
    return dict(block, results={names.get(k, k): v for k, v in block["results"].items()})


def evaluate(rows, arms, detailed=False):
    return restore(archive.evaluate(rows, slots(arms), detailed=detailed))


def by_style(rows, arms):
    styles, both = archive.by_style(rows, slots(arms))
    return {name: restore(block) for name, block in styles.items()}, restore(both)


def retention_interval(values):
    """Resample stories within each cohort. Keep the two 3.3 wordings of a story together."""
    if len(values) != reader.PREVIOUS:
        raise ValueError("Missing history")
    pairs = np.asarray(values, dtype=float).reshape(-1, 2).sum(axis=1)
    rng = np.random.default_rng(29041)
    draws = np.zeros(10000)
    for group in (pairs[:40]+pairs[40:80], pairs[80:]):
        draws += rng.choice(group, size=(len(draws), len(group))).sum(axis=1)
    return [round(float(x), 2) for x in np.percentile(draws*100/len(values), [2.5, 97.5])]


def combined(rows, arms):
    """Use the original scoring definitions with joint intervals on the repeated prompts."""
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
                raise ValueError("Changed historical scores")
            history[field] = result
            if field == name:
                for key, values in responses.items():
                    all_rows[key].extend(values)
        start += size
    rows = historical_rows(groups)
    _, both = by_style(rows[:160], {k:v[:160] for k,v in all_rows.items()})
    if both["results"][BASE] != old["both"]["results"][BASE]:
        raise ValueError("Unmatched historical crossover")
    return history, combined(rows, all_rows), both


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
    result["history"], result["retained"], result["previous_both"] = retained(
        groups, past[:reader.PREVIOUS], current[:reader.PREVIOUS], old)
    reference = old["phrasing"]["results"][BASE]["exact"]
    previous, answers = ([v["answer"] for v in data[reader.PREVIOUS:]] for data in (past, current))
    result["phrasing"] = restore(archive.familiar_scores(
        groups["confirm32"], previous, answers,
        dict(familiar=reference["correct"], familiar_pairs=reference["both"])))
    return result


def run(collect=False):
    if collect:
        if REPORT.exists():
            raise FileExistsError(REPORT)
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    fresh, groups, prompts, stamp, old = inputs()
    expected = None if collect else json.loads(REPORT.read_text())
    if collect:
        first = json.loads(FIRST.read_text()) if FIRST.exists() else None
    else:
        first = json.loads(public_worker.verified(FIRST, expected["first"]))
    if first is not None and (first["identity"] != stamp or set(first["runs"]) != set(MODELS)
                              or set(first["models"]) != set(MODELS)):
        raise ValueError("Changed first-response seal")
    history = historical_rows(groups)
    _, past = archive.collect_arm(BASE, history, prompts, old["identity"], old)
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
    result = dict(**seal, first=digest(FIRST), **reconcile(fresh, groups, arms, old, past["rows"]))
    if inputs()[3] != stamp or digest(FIRST) != result["first"]:
        raise ValueError("Changed scoring inputs")
    if collect:
        save(REPORT, result)
        expected = json.loads(REPORT.read_text())
    if expected != result:
        raise ValueError("Changed reading comparison")
    for name, group in (("fresh", result["fresh"]), ("crossover", result["crossover"]),
                        *result["styles"].items(), ("both", result["both"]), ("retained", result["retained"]),
                        ("previous_both", result["previous_both"]), ("phrasing", result["phrasing"])):
        print(name, "exact/complete pairs", {k: (v["exact"]["correct"],v["exact"]["both"])
                                             for k,v in group["results"].items()})
        print("Changes", group["changes"]["exact"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="collect and seal standalone reading responses")
    run(parser.parse_args().collect)
