"""Check sealed 3.4 comparisons and apply the pre-training acceptance criteria."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from evals import nano32_report, nano33_report as prior, nano34_code_dev as dev
from evals import nano34_development as language
from evals import nano34_reading as reading, nano34_replay as history, nano34_tasks as tasks
from evals.nano12_controls import save
from evals.nano32_report import load, transitions
from evals.nano34_tasks import BASE, KEY, MODELS, STYLES
from model.nano11.sources import digest
from model.nano26.prepare import files

PIN = Path(__file__).with_suffix(".json")
PAIRED = (BASE, KEY)
REASONING = ("relation", "temporal", "inference")
COLUMNS = ("public", "reading", "pairs", "crossover", "both_styles", "reasoning",
           "ranked", "without", *STYLES, "both")


def sources():
    from model.nano34 import prepare, runtime, train
    return files([Path(__file__), Path(nano32_report.__file__), Path(prior.__file__),
                  prepare.PLAN, prepare.PIN, train.PIN, runtime.PIN, tasks.PIN, tasks.REPORT,
                  reading.FIRST, reading.REPORT, history.PIN, history.REPORT, dev.PIN, dev.REPORT,
                  language.FIRST, language.REPORT])


def slots(rows):
    """Use the frozen 3.3 validators in memory. Keep the real names in all saved evidence."""
    if set(rows) not in (set(PAIRED), set(MODELS)):
        raise ValueError("Mismatched model labels")
    return reading.slots(rows)


def comparison(group, n, models=PAIRED, methods=("exact", "ranked")):
    projected = dict(group, results=slots(group["results"]))
    prior.comparison(projected, n, slots(dict.fromkeys(models)), methods)
    return group["results"]


def reading_controls(words, lost):
    retained = comparison(words["retained"], 568)
    comparison(words["phrasing"], 80, methods=("exact",))
    lost["phrasing"] = words["phrasing"]["changes"]["exact"]["losses"]
    together = comparison(words["previous_both"], 80)
    groups = words["history"]
    for name, size, alternate in reading.HISTORY:
        for field in filter(None, (name, alternate)):
            group = groups[field]
            comparison(group, size)
            for method in ("exact", "ranked"):
                lost[field+"_"+method] = group["changes"][method]["losses"]
    for method in ("exact", "ranked"):
        lost["previous_both_"+method] = words["previous_both"]["changes"][method]["losses"]
        for field in ("gains", "losses"):
            n = sum(groups[name]["changes"][method][field] for name, _, _ in reading.HISTORY)
            if n != words["retained"]["changes"][method][field]:
                raise ValueError("Combined reading transitions differ")
        for k in PAIRED:
            hits = [groups[name]["results"][k][method]["correct"] for name, _, _ in reading.HISTORY]
            if (sum(hits) != retained[k][method]["correct"]
                    or not max(0, sum(hits[:2])-80) <= together[k][method]["correct"] <= min(hits[:2])):
                raise ValueError("Unmatched historical reading totals")


def replay_controls(exercises, past, lost):
    def project(group):
        return {k: dict(v, counts=slots(v["counts"])) for k, v in group.items()}

    prior.exercise_controls(dict(exercises, scores=project(exercises["scores"]),
                                 retention=project(exercises["retention"])), lost)
    scores = project({k: past["scores"][k] for k in history.SETS})
    scores["categories"] = project(past["scores"]["categories"])
    _, repeated, prose = prior.replay_controls(dict(past, scores=scores), lost)
    totals = {k: repeated[reading.SLOTS.get(k, k)] for k in (*PAIRED, "gains", "losses")}
    return totals, prose


def check_development(study):
    """The three instructions are repeated measures of 32 programs, outside the adoption gates."""
    scores = study["scores"]
    styles = [scores[f"style_{i}"] for i in range(3)]
    overall, complete = scores["overall"], scores["complete"]
    if study["positive_controls"] != 96 or set(study["code_status"]) != set(PAIRED):
        raise ValueError("Missing development controls")
    for row in [*styles, overall, complete]:
        n = 96 if row is overall else 32
        if set(row["counts"]) != set(PAIRED) or row["total"] != n:
            raise ValueError("Incomplete development scores")
        transitions(row["counts"][BASE], row["counts"][KEY], n, row)
    for field in ("gains", "losses"):
        if sum(row[field] for row in styles) != overall[field]:
            raise ValueError("Mismatched development transitions")
    for k, status in study["code_status"].items():
        counts = [s["counts"][k] for s in styles]
        if (set(status) - {"passed", "failed", "rejected"} or sum(status.values()) != 96
                or any(type(n) is not int or n < 0 for n in status.values())
                or sum(counts) != overall["counts"][k] or status.get("passed", 0) != sum(counts)
                or not max(0, sum(counts)-64) <= complete["counts"][k] <= min(counts)):
            raise ValueError("Mismatched development programs")


def reasoning(row):
    skills = row["skill"]
    if set(skills) != {"literal", *REASONING}:
        raise ValueError("Missing reading skill")
    for group in skills.values():
        n = group["exact"]["correct"]
        if group["total"] != 20 or type(n) is not int or not 0 <= n <= 20:
            raise ValueError("Invalid reading skill count")
    total = sum(skills[name]["exact"]["correct"] for name in REASONING)
    if total + skills["literal"]["exact"]["correct"] != row["exact"]["correct"]:
        raise ValueError("Inconsistent primary reasoning totals")
    return total


def summary(words, exercises, past, development):
    lost = {}
    check_development(development)
    reading_controls(words, lost)
    repeated, prose = replay_controls(exercises, past, lost)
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
            raise ValueError("Invalid within-model passage interval")
        a, b, solved, combined = (exercises["scores"][name]["counts"][k] for name in (*STYLES, "both", "code"))
        if a+b != combined or not max(0, a+b-24) <= solved <= min(a, b):
            raise ValueError("Inconsistent programming totals")
        line = (past["scores"]["public"]["counts"][k], row["exact"]["correct"], row["exact"]["both"],
                other[k]["exact"]["correct"], both[k]["exact"]["correct"], reasoning(row),
                rank, control, a, b, solved)
        matrix[k] = dict(zip(COLUMNS, line, strict=True))
    diff = {k: matrix[KEY][k]-matrix[BASE][k] for k in COLUMNS}
    exact, passage = words["fresh"]["changes"]["exact"], fresh[KEY]["passage"]
    checks = dict(reading=diff["reading"] > 0 and exact["ci95_pp"][0] > 0,
                  passage=matrix[KEY]["ranked"] > matrix[KEY]["without"] and passage["ci95_pp"][0] > 0,
                  reasoning=diff["reasoning"] > 0, complete_pairs=diff["pairs"] > 0,
                  both_styles=diff["both_styles"] > 0,
                  reading_styles=all(s[KEY]["exact"]["correct"] >= s[BASE]["exact"]["correct"] for s in styles),
                  coding=diff["both"] > 0, coding_styles=all(diff[k] >= 0 for k in STYLES),
                  no_losses=not any(lost.values()), prose=prose["after"] <= prose["before"])
    return dict(matrix=matrix, repeated=repeated, lost=lost, checks=checks, eligible=all(checks.values()),
                exact=exact, passage=passage, code_development=development["scores"])


def read(seal=False, recount=False):
    from model.nano34 import prepare, runtime, train
    if seal and PIN.exists():
        raise FileExistsError(PIN)
    stamp = sources()
    if seal or recount:
        with redirect_stdout(StringIO()):
            runtime.verify()
            prepare.training()
            language.run()
            dev.assess()
            reading.run()
            tasks.assess()
            history.assess()
    model = load(runtime.PIN)
    control, baseline = load(language.REPORT), load(language.FIRST)["identity"]
    words, exercises, past, development = map(load, (reading.REPORT, tasks.REPORT, history.REPORT, dev.REPORT))
    pairs = (words["models"], load(tasks.PIN)["identity"]["models"], load(dev.PIN)["identity"]["models"])
    if (control["first"] != digest(language.FIRST) or baseline["model"] != model["weights"]
            or baseline["parent"] != model["parent"] or set(control["scores"]) != set(PAIRED)
            or words["first"] != digest(reading.FIRST) or exercises["first"] != digest(tasks.PIN)
            or development["first"] != digest(dev.PIN)
            or past["files"][str(history.PIN.relative_to(prepare.ROOT))] != digest(history.PIN)
            or any(words[k] != v for k, v in load(reading.FIRST).items())
            or any(v["candidate"] != KEY or v["baseline"] != BASE for v in (exercises, past))
            or any(pair[BASE]["weights"] != model["parent"] or pair[KEY]["weights"] != model["weights"]
                   or pair[KEY]["parent"] != model["parent"] for pair in pairs)
            or any(v["weights"] != model["weights"] for v in (load(train.PIN),
                   load(history.PIN)["identity"]["model"])) or sources() != stamp):
        raise ValueError("Mismatched first responses or checkpoint")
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
    print("Development programs across all three instructions /32", result["code_development"]["complete"]["counts"])
    print("Development answers with and without evidence /384",
          {k: (v["correct"], v["without"]) for k, v in result["language_development"].items()})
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
