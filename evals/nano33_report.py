"""Reconcile first responses and apply the frozen Nano 3.3 acceptance plan."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import math
from pathlib import Path

from evals import nano32_report, nano33_reading as reading, nano33_tasks as tasks, nano33_replay as history
from evals.nano12_controls import save
from evals.nano32_report import SIZES, load, transitions
from evals.nano33_tasks import BASE, KEY, MODELS, STYLES
from model.nano11.sources import digest
from model.nano33 import prepare, runtime, train

PIN = Path(__file__).with_suffix(".json")
PAIRED = (BASE, KEY)
PUBLIC = dict(humanevalplus=18, mbppplus=18, polyglot=10, repoqa=25, ifeval=26, bfcl=20, gsm8k=26)
COLUMNS = ("public", "reading", "pairs", "crossover", "both_styles", "ranked", "without", *STYLES, "both")


def sources():
    return prepare.files([Path(__file__), Path(nano32_report.__file__), prepare.PLAN, prepare.PIN,
                          train.PIN, runtime.PIN, tasks.PIN, tasks.REPORT, reading.FIRST, reading.REPORT,
                          history.PIN, history.REPORT])


def comparison(group, total, models=PAIRED, methods=("exact", "ranked")):
    rows = group["results"]
    if set(rows) != set(models) or any(row["total"] != total for row in rows.values()):
        raise ValueError("Incomplete reading comparison")
    for method in methods:
        delta = group["changes"][method]
        for field, n, change in (("correct", total, delta), ("both", total//2, delta["pairs"])):
            low, high = change["ci95_pp"]
            if not -100 <= low <= high <= 100:
                raise ValueError("Invalid paired interval")
            transitions(rows[BASE][method][field], rows[KEY][method][field], n, change)
        for row in rows.values():
            right, pairs = row[method]["correct"], row[method]["both"]
            if not max(0, right-total//2) <= pairs <= right//2 <= total//2:
                raise ValueError("Inconsistent number of complete pairs")
    return rows


def reading_controls(words, lost):
    comparison(words["retained"], 408)
    comparison(words["phrasing"], 80, methods=("exact",))
    lost["phrasing"] = words["phrasing"]["changes"]["exact"]["losses"]
    for name, n, alternate in reading.HISTORY:
        for field in filter(None, (name, alternate)):
            group = words["history"][field]
            comparison(group, n)
            for method in ("exact", "ranked"):
                lost[field+"_"+method] = group["changes"][method]["losses"]
    for method in ("exact", "ranked"):
        for field in ("gains", "losses"):
            n = sum(words["history"][name]["changes"][method][field] for name, _, _ in reading.HISTORY)
            if n != words["retained"]["changes"][method][field]:
                raise ValueError("Combined reading transitions differ")


def checked(row, n, models=PAIRED):
    counts = row["counts"]
    if (set(counts) != set(models) or row["total"] != n
            or any(type(v) is not int or not 0 <= v <= n for v in counts.values())):
        raise ValueError("Incorrect model, size or count")
    transitions(counts[BASE], counts[KEY], n, row["raw"])
    return counts


def exercise_controls(exercises, lost):
    if (exercises["positive_controls"] != 48 or exercises["retention_controls"] != 168
            or set(exercises["retention"]) != set(SIZES)):
        raise ValueError("Missing exercise controls")
    for name, n in SIZES.items():
        row = exercises["retention"][name]
        checked(row, n)
        lost[name] = row["raw"]["losses"]
    code = {}
    for name in (*STYLES, "both", "code"):
        row = exercises["scores"][name]
        code[name] = checked(row, 48 if name == "code" else 24, MODELS)
        if name in STYLES:
            lost[name] = row["raw"]["losses"]
    return code


def replay_controls(past, lost):
    rows = [past["scores"][name] for name in history.SETS]
    for name, row, n in zip(history.SETS, rows, (143, 80, 80, 160, 80, 120, 80), strict=True):
        checked(row, n, PAIRED if name.startswith("old_") else MODELS)
    public = rows[0]["counts"]
    groups = [checked(past["scores"]["categories"][k], n, MODELS) for k, n in PUBLIC.items()]
    if any(public[k] != sum(row[k] for row in groups) for k in MODELS):
        raise ValueError("Unmatched public totals")
    repeated = {k: sum(row["counts"][k] for row in rows) for k in PAIRED}
    repeated.update({k: sum(row["raw"][k] for row in rows) for k in ("gains", "losses")})
    retained = past["retention"]
    prose = retained["prose"]
    if (retained["total"] != 2176 or prose["rows"] != 331 or prose["targets"] != 36217
            or any(not math.isfinite(prose[k]) or prose[k] < 0 for k in ("before", "after"))):
        raise ValueError("Unmatched retention controls")
    transitions(retained["before"], retained["after"], 2176, retained)
    lost.update(generated=repeated["losses"], sequences=retained["losses"])
    return public, repeated, prose


def summary(words, exercises, past):
    lost = {}
    reading_controls(words, lost)
    code = exercise_controls(exercises, lost)
    public, repeated, prose = replay_controls(past, lost)
    fresh, other, both = (comparison(words[k], 80, MODELS) for k in ("fresh", "crossover", "both"))
    styles = [comparison(words["styles"][name], 80, MODELS) for name in reading.STYLES]
    for field in ("original_boundary", "crossover_original"):
        comparison(words[field], 80)
    matrix = {}
    for k, r in fresh.items():
        a, b = (code[name][k] for name in STYLES)
        if a+b != code["code"][k] or not max(0, a+b-24) <= code["both"][k] <= min(a, b):
            raise ValueError("Inconsistent Python totals")
        for method in ("exact", "ranked"):
            x, y = (style[k][method]["correct"] for style in styles)
            if (x+y != r[method]["correct"] + other[k][method]["correct"]
                    or not max(0, x+y-80) <= both[k][method]["correct"] <= min(x, y)):
                raise ValueError("Inconsistent crossover totals")
        line = (public[k], r["exact"]["correct"], r["exact"]["both"], other[k]["exact"]["correct"],
                both[k]["exact"]["correct"], r["ranked"]["correct"], r["no_passage"]["correct"],
                a, b, code["both"][k])
        matrix[k] = dict(zip(COLUMNS, line, strict=True))
    exact = words["fresh"]["changes"]["exact"]
    diff = {k: matrix[KEY][k]-matrix[BASE][k] for k in COLUMNS}
    checks = dict(reading=diff["reading"] > 0 and exact["ci95_pp"][0] > 0,
                  complete_pairs=diff["pairs"] > 0, both_styles=diff["both_styles"] > 0,
                  reading_styles=all(s[KEY]["exact"]["correct"] >= s[BASE]["exact"]["correct"] for s in styles),
                  coding=diff["both"] > 0, coding_styles=all(diff[k] >= 0 for k in STYLES),
                  no_losses=not any(lost.values()), prose=prose["after"] <= prose["before"])
    return dict(matrix=matrix, repeated=repeated, lost=lost, checks=checks,
                eligible=all(checks.values()), exact=exact)


def read(seal=False, recount=False):
    if seal and PIN.exists():
        raise FileExistsError(PIN)
    stamp = sources()
    if seal or recount:
        with redirect_stdout(StringIO()):
            runtime.verify()
            prepare.training()
            reading.run()
            tasks.assess()
            history.assess()
    model = load(runtime.PIN)
    words, exercises, past = load(reading.REPORT), load(tasks.REPORT), load(history.REPORT)
    peers = load(tasks.PIN)["identity"]["models"]
    if (words["first"] != digest(reading.FIRST) or exercises["first"] != digest(tasks.PIN)
            or any(words[k] != v for k, v in load(reading.FIRST).items())
            or any(v["candidate"] != KEY or v["baseline"] != BASE for v in (exercises, past))
            or any(v["weights"] != model["parent"] for v in (words["models"][BASE], peers[BASE]))
            or any(v["weights"] != model["weights"] for v in (load(train.PIN), words["models"][KEY],
                   peers[KEY], load(history.PIN)["identity"]["model"])) or sources() != stamp):
        raise ValueError("Mismatched first responses or checkpoint")
    result = dict(files=stamp, candidate=KEY, weights=model["weights"], **summary(words, exercises, past))
    if seal:
        save(PIN, result)
    if load(PIN) != result:
        raise ValueError("Changed aggregate evidence")
    print("Local recount verified" if seal or recount else "Saved aggregate results")
    print("Model          Public/143 Exact/80 Pairs/40 Other/80 Both/80 Rank/80 No text/80 Spec/24 Email/24 Both/24")
    for key, row in result["matrix"].items():
        print(f"{key:<14}" + "".join(f"{n:>{w}}" for n, w in zip(
            row.values(), (11, 9, 9, 9, 8, 8, 11, 8, 9, 8), strict=True)))
    print("Primary exact change (pp)", result["exact"]["delta_pp"], "95% interval", result["exact"]["ci95_pp"])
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
