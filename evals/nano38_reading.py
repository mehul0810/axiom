"""Compare new stories with and without the prompt encoder, and replay the 3.7 archive."""
import argparse
import json
from pathlib import Path

import numpy as np

from evals import nano38_controls as controls, nano33_report as grading
from evals.nano38_controls import BASE, KEY, MODELS, PEERS, RAW, digest, files, old, public_worker, save, study
from evals.nano37_reading import check_runs, flatten, scorer, scores, STYLES
from evals.nano34_report import reasoning, transitions
from model.nano31 import runtime as trunk

REPORT = Path(__file__).with_suffix(".json")
FIRST = REPORT.with_name("nano38_reading_first.json")
PAIR = (BASE, KEY)
HISTORY = (("primary37", 80, "primary37_original"), ("crossover37", 80, "crossover37_original"),
           *old.HISTORY)
REFERENCE = dict(primary37="fresh", primary37_original="original_boundary",
                 crossover37="crossover", crossover37_original="crossover_original")
CROSSOVERS = (("previous_both", "both"), ("previous_both36", "previous_both"),
              *((name, name) for name, _ in old.CROSSOVERS[1:]))
PREVIOUS = sum(n for _, n, _ in HISTORY)
RUNS = ("reading", "history", "phrasing", "unassisted")


def rename(arms, source, dest):
    """Translate only the two comparison columns for a frozen scorer."""
    names = dict(zip(source, dest, strict=True))
    return {names.get(k, k): v for k, v in arms.items()}


def slots(arms):
    if set(arms) not in (set(MODELS), set(PAIR)):
        raise ValueError("Unexpected study arm")
    return rename(arms, PAIR, grading.PAIRED)


def restore(block):
    return dict(block, results=rename(block["results"], grading.PAIRED, PAIR))


def evaluate(rows, arms, detailed=False):
    return restore(scorer.evaluate(rows, slots(arms), detailed=detailed))


def by_style(rows, arms):
    styles, both = scorer.by_style(rows, slots(arms))
    return {k: restore(v) for k, v in styles.items()}, restore(both)


def abstention(extra, arms, models=MODELS):
    if set(arms) != set(models):
        raise ValueError("Unexpected abstention arms")
    translated = rename(arms, PAIR, old.PAIR)
    block = old.abstention(extra, translated, old.PAIR if models == PAIR else old.MODELS)
    return dict(block, results=rename(block["results"], old.PAIR, PAIR))


def comparison(fresh, extra, arms, models=MODELS):
    if len(fresh) != 160 or set(arms) != set(models) or any(len(v) != 240 for v in arms.values()):
        raise ValueError("Incomplete fresh results")
    if models == RAW:
        arms = rename(arms, RAW, PAIR)
    primary = {k: flatten(v[:160], "spaced") for k, v in arms.items()}
    original = {k: flatten(arms[k][:160], "original") for k in PAIR}
    result = dict(abstention=abstention(extra, {k: v[160:] for k, v in arms.items()},
                                        PAIR if models == RAW else MODELS))
    for start, name, second in ((0, "fresh", "original_boundary"), (80, "crossover", "crossover_original")):
        section = slice(start, start+80)
        result[name] = evaluate(fresh[section], {k: v[section] for k, v in primary.items()}, True)
        result[second] = evaluate(fresh[section], {k: v[section] for k, v in original.items()})
    result["styles"], result["both"] = by_style(fresh, primary)
    if models == RAW:
        for name, block in result.items():
            if name != "styles":
                block["results"] = rename(block["results"], PAIR, RAW)
        for style in result["styles"].values():
            style["results"] = rename(style["results"], PAIR, RAW)
    return result


def interval(values):
    """Resample whole stories, keeping the two wordings of each story together."""
    if len(values) != PREVIOUS:
        raise ValueError("Incomplete historical measurements")
    pairs = np.asarray(values, dtype=float).reshape(-1, 2).sum(axis=1)
    cut = len(CROSSOVERS)*80
    groups = pairs[:cut].reshape(-1, 2, 40).sum(axis=1)
    rng = np.random.default_rng(29041)
    draws = np.zeros(10000)
    for group in (*groups, pairs[cut:]):
        draws += rng.choice(group, size=(len(draws), len(group))).sum(axis=1)
    return [round(float(x), 2) for x in np.percentile(draws*100/len(values), [2.5, 97.5])]


def combined(rows, arms):
    result = evaluate(rows, arms)
    hits = {}
    for key, values in arms.items():
        predictions = [scores.predictions(r, v) for r, v in zip(rows, values, strict=True)]
        block = result["results"][key]
        hits[key] = {}
        for method in ("exact", "ranked", "no_passage", "adjusted"):
            right = np.asarray(scores.outcomes(predictions, method))
            block[method]["ci95_pct"] = interval(right)
            hits[key][method] = right
        block["passage"]["ci95_pp"] = interval(hits[key]["ranked"] - hits[key]["no_passage"])
    for method, delta in result["changes"].items():
        a, b = (hits[k][method] for k in PAIR)
        delta["ci95_pp"] = interval(b-a)
        pairs = b[::2]*b[1::2] - a[::2]*a[1::2]
        delta["pairs"]["ci95_pp"] = interval(np.repeat(pairs, 2))
    return result


def retained(groups, past, candidate, prior):
    """Recount every convention, counting each historical prompt in the total once."""
    if (len(past) != PREVIOUS+80 or len(candidate) != len(past)
            or set(groups) != {k for k, _, _ in HISTORY}):
        raise ValueError("Incomplete reading archive")
    history, lost = {}, {}
    arms = {k: [] for k in PAIR}
    rows = []

    def check(name, block, reference):
        baseline = reference["results"][BASE]
        if any(baseline[k] != v for k, v in block["results"][BASE].items()):
            raise ValueError("Different baseline scores for " + name)
        for method, delta in block["changes"].items():
            lost[name+"_"+method] = delta["losses"]

    for name, n, alternate in HISTORY:
        if len(groups[name]) != n:
            raise ValueError("Incorrect reading cohort size")
        section = slice(len(rows), len(rows)+n)
        for field, boundary in ((name, "spaced" if alternate else "original"), (alternate, "original")):
            if field is None:
                continue
            values = {k: flatten(v[section], boundary) for k, v in ((BASE, past), (KEY, candidate))}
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
        _, both = by_style(rows[part], {k: v[part] for k, v in arms.items()})
        check(name, both, prior[ref])
        result[name] = both
    reference = prior["phrasing"]["results"][BASE]["exact"]
    before, after = ([r["answer"] for r in v[PREVIOUS:]] for v in (past, candidate))
    phrasing = scorer.familiar_scores(groups["confirm32"], before, after,
                                     dict(familiar=reference["correct"], familiar_pairs=reference["both"]))
    result["phrasing"] = restore(phrasing)
    lost["phrasing"] = phrasing["changes"]["exact"]["losses"]
    return result


def archive():
    """Require sealed first answers on every path. Missing files cannot trigger inference."""
    prior = json.loads(public_worker.verified(old.REPORT, controls.PRIOR))
    first = controls.previous()
    check_runs(first["runs"], ("reading", "history"))
    current = old.identity()
    if current["candidate"] != BASE or first != dict(current, runs=first["runs"]):
        raise ValueError("Different baseline reading study")
    groups, history, prompts, _, _, older, _ = old.archive()
    _, answers = old.collect_candidate(current, history, prompts, first)
    fresh, extra = old.controls.questions()
    groups = dict(primary37=fresh[:80], crossover37=fresh[80:], **groups)
    if (len(fresh)+len(history) != PREVIOUS or len(answers) != PREVIOUS+240
            or len(prompts) != 80 or any(len(groups[k]) != n for k, n, _ in HISTORY)
            or len(extra) != 80 or len(older) != 80):
        raise ValueError("Wrong historical packet")
    missing = ((extra, answers[160:240]), (older, answers[240:320]))
    return groups, fresh+history, prompts, answers[:160]+answers[320:], prior, missing


def identity():
    from model.nano38 import prepare, runtime
    seal = json.loads(controls.PIN.read_text())
    if seal["identity"] != controls.stamp():
        raise ValueError("Control inputs changed")
    models = seal["identity"]["models"]
    check_runs(seal["runs"], (BASE, *PEERS, RAW[0]))
    pin = runtime.verify()
    if (pin["baseline"] != models[BASE]["weights"] or pin["parent"] != pin["baseline"]
            or pin["base"] != trunk.verify()["weights"]):
        raise ValueError("Different comparison baseline or model parent")
    modules = (controls, scorer, scores, grading, old, old.controls, old.old, study, runtime, trunk)
    stamp = files([Path(__file__), *(Path(m.__file__) for m in modules), controls.PIN, runtime.PIN,
                   trunk.PIN, prepare.PLAN, prepare.PIN, old.REPORT, old.FIRST])
    return dict(candidate=KEY, baseline=BASE, files=stamp,
                models={**models, KEY: controls.worker.identity(KEY, pin)}, controls=seal["runs"],
                unassisted_models={**seal["identity"]["unassisted"], RAW[1]: controls.worker.identity(RAW[1], pin)})


def collect_candidate(current, history, prompts, missing, first):
    """Keep each unlabeled job below the worker limit. Share the fresh prompts across arms."""
    fresh = controls.public_rows()
    earlier = [dict(prompt=q) for extra, _ in missing for q, _ in extra]
    # Send the first 160 historical prompts with the fresh panel so a
    # single worker can finish the remaining ranked historical prompts.
    packets = dict(reading=fresh+earlier+study.unlabeled(history[:160]),
                   history=study.unlabeled(history[160:]), phrasing=[dict(prompt=q) for q in prompts])
    if (len(history) != PREVIOUS or len(prompts) != 80 or len(fresh) != 240 or len(earlier) != 160
            or len({r["prompt"] for block in packets.values() for r in block}) != 400+PREVIOUS+80):
        raise ValueError("Repeated or missing comparison input")
    if first is not None:
        check_runs(first["runs"], RUNS)
        if first != dict(current, runs=first["runs"]):
            raise ValueError("Different first response inputs")
    runs, answers = {}, []
    for label, rows in packets.items():
        sha = first["runs"][label] if first is not None else None
        runs[label], result = controls.arm(label+"-"+KEY, KEY, rows, current["models"][KEY], sha)
        answers.extend(result)
    sha = first["runs"]["unassisted"] if first is not None else None
    runs["unassisted"], raw = controls.arm("fresh-"+RAW[1], RAW[1], fresh,
                                          current["unassisted_models"][RAW[1]], sha)
    check_runs(runs, RUNS)
    return dict(current, runs=runs), answers, raw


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
    groups, history, prompts, past, prior, missing = archive()
    fresh, extra = controls.questions()
    if {r["passage"] for r in history} & {r["passage"] for r in fresh}:
        raise ValueError("Reused historical passage")
    seal, candidate, raw = collect_candidate(current, history, prompts, missing, first)
    if current != identity():
        raise ValueError("Changed inputs during comparison")
    if first is None:
        save(FIRST, seal)
    if json.loads(FIRST.read_text()) != seal:
        raise ValueError("Changed first answers")
    arms[KEY] = candidate[:240]
    base = comparison(fresh, extra, {RAW[0]: arms.pop(RAW[0]), RAW[1]: raw}, RAW)
    earlier = {}
    for (field, reference, offset), (tasks, previous) in zip(
            (("previous_abstention", "abstention", 240), ("older_abstention", "previous_abstention", 320)),
            missing, strict=True):
        pairs = abstention(tasks, {BASE: previous, KEY: candidate[offset:offset+80]}, PAIR)
        if pairs["results"][BASE] != prior[reference]["results"][BASE]:
            raise ValueError("Changed baseline abstention scores")
        earlier[field] = pairs
    result = dict(**seal, first=digest(FIRST), unassisted=base, **earlier,
                  **comparison(fresh, extra, arms), **retained(groups, past, candidate[400:], prior))
    if current != identity() or result["first"] != digest(FIRST):
        raise ValueError("Changed scoring inputs")
    if collect:
        save(REPORT, result)
        expected = json.loads(REPORT.read_text())
    if result != expected:
        raise ValueError("Changed reading comparison")
    print("Verified reading", digest(REPORT))
    return result


def missing_scores(block, pair):
    rows = block["results"]
    if set(rows) != set(pair):
        raise ValueError("Changed missing-evidence arms")
    for row in rows.values():
        a, b = row["answerable"], row["unknown"]
        if row["total"] != 40 or not max(0, a+b-40) <= row["both"] <= min(a, b):
            raise ValueError("Impossible missing-evidence totals")
    for field in ("answerable", "unknown", "both"):
        transitions(*(rows[k][field] for k in pair), 40, block["changes"][field])
    return rows


def validate_extra(words, model, controls_used):
    """Check unassisted measurements and earlier abstention losses without local weights."""
    check_runs(words["runs"], RUNS)
    check_runs(words["controls"], (BASE, *PEERS, RAW[0]))
    baseline = json.loads(public_worker.verified(old.REPORT, controls.PRIOR))
    raw = controls_used["identity"]["unassisted"]
    frozen = controls.worker.identity(RAW[0], json.loads(trunk.PIN.read_text()))
    if (raw != {RAW[0]: frozen} or model["base"] != baseline["models"][BASE]["parent"]
            or raw[RAW[0]]["weights"] != model["base"] or model["base"] != words["models"][BASE]["parent"]
            or words["unassisted_models"] != {**raw, RAW[1]: controls.worker.identity(RAW[1], model)}
            or words["controls"] != controls_used["runs"]
            or words["older_abstention"]["results"][BASE] != baseline["previous_abstention"]["results"][BASE]):
        raise ValueError("Changed base model, comparison arms or earlier control")
    missing_scores(words["older_abstention"], PAIR)
    losses = {"older_abstention_"+k: words["older_abstention"]["changes"][k]["losses"]
              for k in ("answerable", "unknown", "both")}
    base = words["unassisted"]
    for block in (base["fresh"], base["crossover"], base["both"], base["original_boundary"],
                  base["crossover_original"], *(base["styles"][name] for name in STYLES)):
        if set(block["results"]) != set(RAW):
            raise ValueError("Expected unassisted models")
        grading.comparison(dict(block, results=rename(block["results"], RAW, grading.PAIRED)), 80)
        for field in ("exact", "ranked"):
            delta = block["changes"][field]
            if any(delta["pairs"][k] > delta[k] for k in ("gains", "losses")):
                raise ValueError("Inconsistent paired transitions")
    missing = missing_scores(base["abstention"], RAW)
    matrix = {}
    for key in RAW:
        fresh, other, both = (base[name]["results"][key] for name in ("fresh", "crossover", "both"))
        for field in ("exact", "ranked"):
            a, b = (base["styles"][s]["results"][key][field]["correct"] for s in STYLES)
            if (a+b != fresh[field]["correct"]+other[field]["correct"]
                    or not max(0, a+b-80) <= both[field]["correct"] <= min(a, b)):
                raise ValueError("Invalid unassisted crossover totals")
        for row in (fresh, other):
            transitions(row["no_passage"]["correct"], row["ranked"]["correct"], 80, row["passage"])
            lo, hi = row["passage"]["ci95_pp"]
            if not -100 <= lo <= hi <= 100:
                raise ValueError("Invalid unassisted passage interval")
        matrix[key] = dict(reading=fresh["exact"]["correct"], reasoning=reasoning(fresh),
                           pairs=fresh["exact"]["both"], alternate=other["exact"]["correct"],
                           both_styles=both["exact"]["correct"], ranked=fresh["ranked"]["correct"],
                           without=fresh["no_passage"]["correct"], answerable=missing[key]["answerable"],
                           unknown=missing[key]["unknown"], complete=missing[key]["both"])
    return matrix, losses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    run(parser.parse_args().collect)
