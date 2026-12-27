"""Compare five readers, then replay every sealed 3.6 reading and abstention decision."""
import argparse
import json
from pathlib import Path

import numpy as np

from evals import nano37_controls as controls
from evals.nano37_controls import BASE, KEY, MODELS, PEERS, digest, files, old, public_worker, save
from evals.nano36_reading import check_runs, flatten, scorer, scores, STYLES
from evals import nano35_reader as archive_reader, reading_collect as study

REPORT = Path(__file__).with_suffix(".json")
FIRST = REPORT.with_name("nano37_reading_first.json")
HISTORY = (("primary36", 80, "primary36_original"), ("crossover36", 80, "crossover36_original"),
           *old.HISTORY)
REFERENCE = dict(primary36="fresh", primary36_original="original_boundary",
                 crossover36="crossover", crossover36_original="crossover_original")
CROSSOVERS = (("previous_both", "both"), ("previous_both35", "previous_both"),
              ("previous_both34", "previous_both34"), ("previous_both33", "previous_both33"))
PREVIOUS = sum(n for _,n,_ in HISTORY)
PAIR = (BASE, KEY)
SLOTS = {BASE:scorer.BASE, KEY:scorer.KEY}


def slots(arms):
    """Translate column names only at the boundary of the original paired scorer."""
    if set(arms) not in (set(MODELS), set(PAIR)):
        raise ValueError("Unexpected model comparison")
    return {SLOTS.get(k,k):v for k,v in arms.items()}


def restore(block):
    names = {v:k for k,v in SLOTS.items()}
    return dict(block, results={names.get(k,k):v for k,v in block["results"].items()})


def evaluate(rows, arms, detailed=False):
    return restore(scorer.evaluate(rows, slots(arms), detailed=detailed))


def by_style(rows, arms):
    styles, both = scorer.by_style(rows, slots(arms))
    return {k:restore(v) for k,v in styles.items()}, restore(both)


def abstention(extra, outputs, models=MODELS):
    """Measure the two questions separately and the same story correct in both conditions."""
    if (len(extra) != 80 or set(outputs) != set(models)
            or any((target == "unknown") != bool(i%2) for i,(_,target) in enumerate(extra))):
        raise ValueError("Incomplete abstention cohort")
    results, hits = {}, {}
    for model, rows in outputs.items():
        right = [int(row["answer"].strip() == target) for (_,target),row in zip(extra,rows,strict=True)]
        a,b = right[::2],right[1::2]
        hits[model] = dict(answerable=a,unknown=b,both=[x*y for x,y in zip(a,b,strict=True)])
        results[model] = dict(total=len(a),**{name:sum(v) for name,v in hits[model].items()})

    changes = {}
    for name in hits[KEY]:
        # The original scorer expects two rows per story. Repeating one binary
        # decision twice gives precisely that decision as the joint outcome.
        pairs = {k:np.repeat(v[name],2).tolist() for k,v in hits.items()}
        changes[name] = scorer.transition(slots(pairs))["pairs"]
    return dict(results=results, changes=changes)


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


def interval(values):
    """Resample whole stories, keeping both instructions together in all crossover panels."""
    if len(values) != PREVIOUS:
        raise ValueError("Incomplete historical measurements")
    pairs = np.asarray(values,dtype=float).reshape(-1,2).sum(axis=1)
    cut = len(CROSSOVERS)*80
    groups = pairs[:cut].reshape(-1,2,40).sum(axis=1)
    rng = np.random.default_rng(29041)
    draws = np.zeros(10000)
    for group in (*groups, pairs[cut:]):
        draws += rng.choice(group,size=(len(draws),len(group))).sum(axis=1)
    return [round(float(x),2) for x in np.percentile(draws*100/len(values),[2.5,97.5])]


def combined(rows, arms):
    result = evaluate(rows, arms)
    hits = {}
    for key, values in arms.items():
        predictions = [scores.predictions(r,v) for r,v in zip(rows,values,strict=True)]
        block = result["results"][key]
        hits[key] = {}
        for method in ("exact","ranked","no_passage","adjusted"):
            right = np.asarray(scores.outcomes(predictions,method))
            block[method]["ci95_pct"] = interval(right)
            hits[key][method] = right
        block["passage"]["ci95_pp"] = interval(hits[key]["ranked"] - hits[key]["no_passage"])
    for method, delta in result["changes"].items():
        a,b = (hits[k][method] for k in PAIR)
        delta["ci95_pp"] = interval(b-a)
        pairs = b[::2]*b[1::2] - a[::2]*a[1::2]
        delta["pairs"]["ci95_pp"] = interval(np.repeat(pairs,2))
    return result


def retained(groups, past, candidate, prior):
    """Recheck both token boundaries without double-counting them in the 1,048."""
    if (len(past) != PREVIOUS+80 or len(candidate) != len(past)
            or set(groups) != {k for k,_,_ in HISTORY}):
        raise ValueError("Incomplete reading archive")
    history, lost = {}, {}
    arms = {k:[] for k in PAIR}
    rows = []

    def check(name, block, reference):
        baseline = reference["results"][BASE]
        if any(baseline[k] != v for k,v in block["results"][BASE].items()):
            raise ValueError("Different baseline scores for "+name)
        for method, delta in block["changes"].items():
            lost[name+"_"+method] = delta["losses"]

    for name,n,alternate in HISTORY:
        if len(groups[name]) != n:
            raise ValueError("Incorrect reading cohort size")
        section = slice(len(rows), len(rows)+n)
        for field, boundary in ((name,"spaced" if alternate else "original"), (alternate,"original")):
            if field is None:
                continue
            values = {k:flatten(v[section],boundary) for k,v in ((BASE,past),(KEY,candidate))}
            reference = prior[REFERENCE[field]] if field in REFERENCE else prior["history"][field]
            history[field] = evaluate(groups[name],values)
            check(field,history[field],reference)
            if field == name:
                for k in PAIR:
                    arms[k].extend(values[k])
        rows.extend(groups[name])
    result = dict(history=history,retained=combined(rows,arms),lost=lost)
    for i,(name,ref) in enumerate(CROSSOVERS):
        part = slice(i*160,(i+1)*160)
        _, both = by_style(rows[part],{k:v[part] for k,v in arms.items()})
        check(name,both,prior[ref])
        result[name] = both
    reference = prior["phrasing"]["results"][BASE]["exact"]
    before, after = ([r["answer"] for r in v[PREVIOUS:]] for v in (past,candidate))
    phrasing = scorer.familiar_scores(groups["confirm32"],before,after,
                                     dict(familiar=reference["correct"],familiar_pairs=reference["both"]))
    result["phrasing"] = restore(phrasing)
    lost["phrasing"] = phrasing["changes"]["exact"]["losses"]
    return result


def archive():
    """Verify the 3.6 packet and load only existing, content-addressed responses."""
    prior = json.loads(public_worker.verified(old.REPORT,controls.PRIOR))
    first = controls.previous()
    # A non-null first record and both digests are required before entering
    # the old reader. A missing private file must fail instead of regenerating.
    check_runs(first["runs"],("reading","phrasing"))
    current = old.identity()
    if current["candidate"] != BASE or first != dict(current,runs=first["runs"]):
        raise ValueError("Different baseline reading study")
    earlier, previous, prompts, _, _ = archive_reader.control_inputs()
    groups = dict(primary35=earlier[:80],crossover35=earlier[80:],**previous)
    history = [r for name,_,_ in old.HISTORY for r in groups[name]]
    _, answers = old.collect_candidate(current,history,prompts,first)
    fresh, extra = old.controls.questions()
    groups = dict(primary36=fresh[:80],crossover36=fresh[80:],**groups)
    if (len(fresh)+len(history) != PREVIOUS or len(answers) != PREVIOUS+160
            or len(prompts) != 80 or any(len(groups[k]) != n for k,n,_ in HISTORY)):
        raise ValueError("Wrong historical packet")
    return groups, fresh+history, prompts, answers[:160]+answers[240:], prior, extra, answers[160:240]


def identity():
    from model.nano31 import runtime as trunk
    from model.nano37 import prepare, runtime
    seal = json.loads(controls.PIN.read_text())
    if seal["identity"] != controls.stamp():
        raise ValueError("Control inputs changed")
    models = seal["identity"]["models"]
    check_runs(seal["runs"], (BASE,*PEERS))
    pin = runtime.verify()
    if pin["baseline"] != models[BASE]["weights"] or pin["parent"] != trunk.verify()["weights"]:
        raise ValueError("Different comparison baseline or model parent")
    paths = [Path(m.__file__) for m in (controls, scorer, scores, old, old.controls, archive_reader, study, runtime)]
    stamp = files([Path(__file__), *paths, controls.PIN, runtime.PIN, trunk.PIN, prepare.PLAN, prepare.PIN,
                   old.REPORT, old.FIRST])
    return dict(candidate=KEY,baseline=BASE,files=stamp,
                models={**models,KEY:{k:pin[k] for k in ("weights","parent")}},
                controls=seal["runs"])


def collect_candidate(current, history, prompts, first):
    """Split into 320 and 1,128 prompts. Neither worker receives reference answers."""
    packets = dict(reading=controls.public_rows()+old.controls.public_rows()[160:],
                   history=study.unlabeled(history)+[dict(prompt=q) for q in prompts])
    if (len(history) != PREVIOUS or len(prompts) != 80 or len(packets["reading"]) != 320
            or len({r["prompt"] for block in packets.values() for r in block}) != 320+PREVIOUS+80):
        raise ValueError("Repeated or missing comparison input")
    if first is not None:
        check_runs(first["runs"], packets)
        if first != dict(current,runs=first["runs"]):
            raise ValueError("Different first response inputs")
    runs, answers = {}, []
    for label, rows in packets.items():
        sha = first["runs"][label] if first is not None else None
        runs[label], result = controls.arm(label+"-"+KEY,KEY,rows,current["models"][KEY],sha)
        answers.extend(result)
    check_runs(runs,packets)
    return dict(current,runs=runs), answers


def run(collect=False):
    if collect and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if collect else json.loads(REPORT.read_text())
    if collect:
        first = json.loads(FIRST.read_text()) if FIRST.exists() else None
    else:
        first = json.loads(public_worker.verified(FIRST,expected["first"]))
    current = identity()
    arms = controls.controls()
    groups,history,prompts,past,prior,earlier,previous = archive()
    fresh, extra = controls.questions()
    if {r["passage"] for r in history} & {r["passage"] for r in fresh}:
        raise ValueError("Reused historical passage")
    seal, candidate = collect_candidate(current,history,prompts,first)
    if current != identity():
        raise ValueError("Changed inputs during comparison")
    if first is None:
        save(FIRST,seal)
    if json.loads(FIRST.read_text()) != seal:
        raise ValueError("Changed first answers")
    arms[KEY] = candidate[:240]
    pairs = abstention(earlier,{BASE:previous, KEY:candidate[240:320]},PAIR)
    if pairs["results"][BASE] != prior["abstention"]["results"][BASE]:
        raise ValueError("Changed baseline abstention scores")
    result = dict(**seal,first=digest(FIRST),previous_abstention=pairs,
                  **comparison(fresh,extra,arms), **retained(groups,past,candidate[320:],prior))
    if current != identity() or result["first"] != digest(FIRST):
        raise ValueError("Changed scoring inputs")
    if collect:
        save(REPORT,result)
        expected = json.loads(REPORT.read_text())
    if result != expected:
        raise ValueError("Changed reading comparison")
    print("Verified reading",digest(REPORT))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect",action="store_true")
    run(parser.parse_args().collect)
