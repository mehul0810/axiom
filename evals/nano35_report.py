"""Reconcile Nano 3.5 first responses and apply the criteria fixed before training."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from evals import nano34_report as protocol, nano35_reading as reading
from evals import nano35_tasks as tasks, nano35_replay as history
from evals.nano34_report import COLUMNS, digest, files, load, prior, reasoning, save, transitions
from evals.nano35_tasks import BASE, KEY, MODELS, STYLES

PIN = Path(__file__).with_suffix(".json")
PAIRED = (BASE, KEY)


def slots(values):
    if set(values) not in (set(PAIRED), set(MODELS)):
        raise ValueError("Unexpected comparison models")
    return reading.slots(values)


def comparison(group, n, models=PAIRED, methods=("exact", "ranked")):
    prior.comparison(dict(group, results=slots(group["results"])), n, slots(dict.fromkeys(models)), methods)
    return group["results"]


def reading_controls(words, lost):
    groups = words["history"]
    retained = comparison(words["retained"], 728)
    comparison(words["phrasing"], 80, methods=("exact",))
    lost["phrasing"] = words["phrasing"]["changes"]["exact"]["losses"]
    sizes = {f: n for name, n, alternate in reading.HISTORY for f in (name, alternate) if f}
    if set(groups) != set(sizes):
        raise ValueError("Incomplete reading history")
    crossovers = ("previous_both", "previous_both33")
    for name, n in {**sizes, **dict.fromkeys(crossovers, 80)}.items():
        group = words[name] if name in crossovers else groups[name]
        comparison(group, n)
        for method in ("exact", "ranked"):
            lost[name+"_"+method] = group["changes"][method]["losses"]
    for method in ("exact", "ranked"):
        for field in ("gains", "losses"):
            n = sum(groups[name]["changes"][method][field] for name, _, _ in reading.HISTORY)
            if n != words["retained"]["changes"][method][field]:
                raise ValueError("Inconsistent history transitions")
        for k in PAIRED:
            hits = [groups[name]["results"][k][method]["correct"] for name, _, _ in reading.HISTORY]
            if sum(hits) != retained[k][method]["correct"]:
                raise ValueError("Inconsistent history totals")
            for i, name in enumerate(crossovers):
                a, b = hits[2*i:2*i+2]
                if not max(0, a+b-80) <= words[name]["results"][k][method]["correct"] <= min(a, b):
                    raise ValueError("Inconsistent historical crossover")


def repeated_controls(exercises, past, lost):
    def project(group):
        return {k: dict(v, counts=slots(v["counts"])) for k, v in group.items()}

    prior.exercise_controls(dict(exercises, scores=project(exercises["scores"]),
                                 retention=project(exercises["retention"])), lost)
    scores = project({k: past["scores"][k] for k in history.SETS})
    scores["categories"] = project(past["scores"]["categories"])
    _, repeated, prose = prior.replay_controls(dict(past, scores=scores), lost)
    return {k: repeated[reading.SLOTS.get(k, k)] for k in (*PAIRED, "gains", "losses")}, prose


def code_counts(scores, model, total):
    a, b, both, combined = [scores[name]["counts"][model] for name in (*STYLES, "both", total)]
    if a+b != combined or not max(0, a+b-24) <= both <= min(a, b):
        raise ValueError("Inconsistent Python totals")
    return a, b, both


def development_gain(dev):
    scores = dev["scores"]
    if (dev["positive_controls"] != 48 or set(dev["code_status"]) != set(PAIRED)
            or set(scores) != {*STYLES, "both", "overall"}):
        raise ValueError("Missing development controls")
    for name, row in scores.items():
        prior.checked(dict(row, counts=slots(row["counts"]), raw=row), 48 if name == "overall" else 24)
    overall = scores["overall"]
    for field in ("gains", "losses"):
        if sum(scores[name][field] for name in STYLES) != overall[field]:
            raise ValueError("Inconsistent development transitions")
    for k, status in dev["code_status"].items():
        code_counts(scores, k, "overall")
        if (set(status) - {"passed", "failed", "rejected"} or sum(status.values()) != 48
                or any(type(n) is not int or n < 0 for n in status.values())
                or status.get("passed", 0) != overall["counts"][k]):
            raise ValueError("Mismatched development verdicts")
    return scores["both"]["counts"][KEY] > scores["both"]["counts"][BASE]


def summary(words, exercises, past, development):
    lost = {}
    reading_controls(words, lost)
    repeated, prose = repeated_controls(exercises, past, lost)
    fresh, other, both = (comparison(words[k], 80, MODELS) for k in ("fresh", "crossover", "both"))
    styles = [comparison(words["styles"][name], 80, MODELS) for name in reading.STYLES]
    for name in ("original_boundary", "crossover_original"):
        comparison(words[name], 80)
    matrix = {}
    for k in MODELS:
        row = fresh[k]
        for method in ("exact", "ranked"):
            x, y = (style[k][method]["correct"] for style in styles)
            if (x+y != row[method]["correct"] + other[k][method]["correct"]
                    or not max(0, x+y-80) <= both[k][method]["correct"] <= min(x, y)):
                raise ValueError("Inconsistent crossover totals")
        rank, control = row["ranked"]["correct"], row["no_passage"]["correct"]
        transitions(control, rank, 80, row["passage"])
        low, high = row["passage"]["ci95_pp"]
        if not -100 <= low <= high <= 100:
            raise ValueError("Invalid passage interval")
        line = (past["scores"]["public"]["counts"][k], row["exact"]["correct"], row["exact"]["both"],
                other[k]["exact"]["correct"], both[k]["exact"]["correct"], reasoning(row),
                rank, control, *code_counts(exercises["scores"], k, "code"))
        matrix[k] = dict(zip(COLUMNS, line, strict=True))
    diff = {k: matrix[KEY][k]-matrix[BASE][k] for k in COLUMNS}
    exact, passage = words["fresh"]["changes"]["exact"], fresh[KEY]["passage"]
    checks = dict(reading=diff["reading"] > 0 and exact["ci95_pp"][0] > 0,
                  passage=matrix[KEY]["ranked"] > matrix[KEY]["without"] and passage["ci95_pp"][0] > 0,
                  reasoning=diff["reasoning"] > 0, complete_pairs=diff["pairs"] > 0,
                  both_styles=diff["both_styles"] > 0,
                  reading_styles=all(s[KEY]["exact"]["correct"] >= s[BASE]["exact"]["correct"] for s in styles),
                  coding=diff["both"] > 0, coding_styles=all(diff[k] >= 0 for k in STYLES),
                  coding_development=development_gain(development),
                  no_losses=not any(lost.values()), prose=prose["after"] <= prose["before"])
    return dict(matrix=matrix, repeated=repeated, lost=lost, checks=checks, eligible=all(checks.values()),
                exact=exact, passage=passage, code_development=development["scores"])


def dependencies():
    from evals import nano35_code_dev as dev, nano35_development as language
    from model.nano35 import prepare, runtime, train
    return dev, language, prepare, runtime, train


def sources(dev, language, prepare, runtime, train):
    modules = (protocol, prior, protocol.nano32_report, dev, language, tasks, history, reading, reading.reader)
    return files([Path(__file__), *(Path(m.__file__) for m in modules), prepare.PLAN, prepare.PIN,
                  train.PIN, runtime.PIN, tasks.PIN, tasks.REPORT, reading.CONTROLS, reading.FIRST, reading.REPORT,
                  history.PIN, history.REPORT, dev.PIN, dev.REPORT, language.FIRST, language.REPORT])


def read(seal=False, recount=False):
    if seal and PIN.exists():
        raise FileExistsError(PIN)
    modules = dependencies()
    dev, language, prepare, runtime, train = modules
    stamp = sources(*modules)
    if seal or recount:
        with redirect_stdout(StringIO()):
            runtime.verify()
            prepare.load()
            language.run()
            dev.assess()
            reading.run()
            tasks.assess()
            history.assess()
    model = load(runtime.PIN)
    control, baseline = load(language.REPORT), load(language.FIRST)["identity"]
    words, exercises, past, development = map(load, (reading.REPORT, tasks.REPORT, history.REPORT, dev.REPORT))
    pairs = (words["models"], load(tasks.PIN)["identity"]["models"], load(dev.PIN)["identity"]["models"])
    replay = load(history.PIN)["identity"]
    controls = load(reading.CONTROLS)
    for field in ("models", "runs"):
        if controls[field] != {k: v for k, v in words[field].items() if k != KEY}:
            raise ValueError("Changed reading controls")
    if (control["first"] != digest(language.FIRST) or baseline["model"] != model["weights"]
            or baseline["parent"] != model["parent"] or set(control["scores"]) != set(PAIRED)
            or words["first"] != digest(reading.FIRST) or exercises["first"] != digest(tasks.PIN)
            or development["first"] != digest(dev.PIN) or load(train.PIN)["weights"] != model["weights"]
            or past["files"][str(history.PIN.relative_to(prepare.ROOT))] != digest(history.PIN)
            or any(words[k] != v for k, v in load(reading.FIRST).items())
            or any(v["candidate"] != KEY or v["baseline"] != BASE for v in (exercises, past, replay))
            or any(set(pair) != set(names) for pair, names in zip(pairs, (MODELS, MODELS, PAIRED), strict=True))
            or any(pair[BASE]["weights"] != model["parent"] or pair[KEY]["weights"] != model["weights"]
                   or pair[KEY]["parent"] != model["parent"] for pair in pairs)
            or any(pairs[0][k].get(f) != v for k in MODELS[2:] for f, v in pairs[1][k].items())
            or any(replay["model"][k] != model[k] for k in ("weights", "parent")) or sources(*modules) != stamp):
        raise ValueError("Changed first responses or checkpoint")
    for row in control["scores"].values():
        sizes = dict(article=128, direct=192, join=192)
        if "missing" in row:
            sizes["missing"] = 192
        if any(type(row[k]) is not int or not 0 <= row[k] <= n for k, n in sizes.items()):
            raise ValueError("Incomplete language development scores")
    result = dict(files=stamp, candidate=KEY, weights=model["weights"], language_development=control["scores"],
                  **summary(words, exercises, past, development))
    if seal:
        save(PIN, result)
    if load(PIN) != result:
        raise ValueError("Changed aggregate evidence")
    print("Local recount verified" if seal or recount else "Saved aggregate results")
    print("Model          Public/143 Exact/80 Pairs/40 Other/80 Both/80 Reason/60 Rank/80 No text/80 Spec/24 Email/24 Both/24")
    for key, row in result["matrix"].items():
        print(f"{key:<14}" + "".join(f"{n:>{w}}" for n, w in zip(
            row.values(), (11, 9, 9, 9, 8, 10, 8, 11, 8, 9, 8), strict=True)))
    for name, field in (("Primary free answer gain", "exact"), ("Ranking gain from passage", "passage")):
        print(name, "(pp)", result[field]["delta_pp"], "95% interval", result[field]["ci95_pp"])
    print("Development programs passed in both styles /24", result["code_development"]["both"]["counts"])
    print("Development free answers article/128 direct/192 join/192",
          {k: tuple(v[f] for f in ("article", "direct", "join")) for k, v in control["scores"].items()})
    print("Repeated including public /743", result["repeated"])
    print("Prior losses by check", {k: n for k, n in result["lost"].items() if n})
    print("Eligible for separate review" if result["eligible"] else "Keep existing models. Failed checks",
          ", ".join(k for k, v in result["checks"].items() if not v))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--seal", action="store_true")
    action.add_argument("--recount", action="store_true")
    read(**vars(parser.parse_args()))
