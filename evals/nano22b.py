"""Apply the pre-training decision rules to the sealed 2.2 comparison."""
import argparse
import json
from pathlib import Path

from evals import nano22b_collect as collect, nano22b_grades as grades, nano22b_retention as retention
from evals import nano22b_prior as prior
from evals.nano12_controls import save
from model.nano11.sources import digest

PIN = Path(__file__).with_name("nano22b_decision.json")
PUBLIC = ("holdout", "code", "expanded")
PRIOR = (*grades.pilot.HISTORY, "pilot")
RAW, KEY = collect.RAW, collect.KEY
MODELS = (collect.PARENT, KEY, collect.controls.QWEN, collect.BASE, RAW, collect.REPEAT)


def previous_losses(record, protected):
    if set(protected["retention"]) != {"repeat", "balanced"}:
        raise ValueError("Missing earlier-skill comparison")
    for arm in protected["retention"].values():
        if set(arm) != set(retention.pilot.BASELINE):
            raise ValueError("Missing retention split")
        for k, row in arm.items():
            n = retention.pilot.TOTALS[k]
            if (any(type(row[x]) != int or not 0 <= row[x] <= n
                    for x in ("before","after","gains","losses"))
                    or row["before"] != retention.pilot.BASELINE[k]
                    or row["after"] != row["before"] + row["gains"] - row["losses"]
                    or row["losses"] > row["before"] or row["gains"] > n-row["before"]):
                raise ValueError("Inconsistent prior successes")
    integrated = protected["integrated"]
    if {k: r["total"] for k,r in integrated.items()} != retention.SIZES:
        raise ValueError("Missing integrated checks")
    for row in integrated.values():
        if (any(type(row[k]) != int or row[k] < 0 for k in ("gains","losses","rerun"))
                or not row["gains"]+row["losses"] <= row["rerun"] <= row["total"]):
            raise ValueError("Invalid integrated changes")
    lost = {key:{k:record[k]["versus_parent"][key]["losses"] for k in PRIOR} for key in (RAW, KEY)}
    lost[RAW].update({k:r["losses"] for k,r in protected["retention"]["balanced"].items()})
    lost[KEY].update({k:r["losses"] for k,r in integrated.items()})
    return lost


def decision(record, protected, additional):
    if any(record[k]["total"] != n for k,n in grades.SIZES.items()):
        raise ValueError("Mismatched samples")
    lost = previous_losses(record, protected)
    for key, mode in ((RAW,"raw"), (KEY,"integrated")):
        if set(additional[mode]) != set(prior.SIZES[mode]):
            raise ValueError("Missing earlier development group")
        lost[key].update({k:r["losses"] for k,r in additional[mode].items()})
    fresh = record["blind"]
    totals = {key:sum(record[k]["counts"][key] for k in PUBLIC) for key in MODELS}
    criteria = {}
    for key, parent in ((KEY, collect.PARENT), (RAW, collect.BASE)):
        controls = (parent, collect.REPEAT)
        criteria[key] = dict(
            public=totals[key]*100 > 40*143,
            unseen=fresh["counts"][key] >= 10,
            execution=record["dev-program"]["counts"][key] >= 30,
            preserved=not any(lost[key].values()),
            instructions=all(fresh["suites"][key]["instruction"] > fresh["suites"][c]["instruction"]
                             for c in controls),
            implementations=all(fresh["suites"][key]["implementation"] > fresh["suites"][c]["implementation"]
                                for c in controls),
            pairs=all(fresh["complete"][key] > fresh["complete"][c] for c in controls))
    return dict(public=totals, lost=lost, criteria=criteria,
                eligible_for_confirmation=all(all(row.values()) for row in criteria.values()))


def evidence():
    paths = (Path(__file__), collect.train.PIN, collect.PINS, grades.GRADES, grades.REPORT,
             Path(grades.__file__), Path(collect.__file__), collect.controls.PINS,
             retention.REPORT, prior.REPORT, collect.data.pilot.HERE/"BALANCED.md")
    return {p.name:digest(p) for p in paths}


def verify(*, seal=False, recount=False):
    files = evidence()
    if not seal and files != json.loads(PIN.read_text())["files"]:
        raise ValueError("Changed assessment or retention evidence")
    report = json.loads(grades.REPORT.read_text())
    if (seal or recount) and report != grades.assess():
        raise ValueError("Cannot reproduce graded comparison")
    result = dict(files=files, **decision(report, retention.read(), prior.read()))
    if evidence() != files:
        raise ValueError("Assessment changed")
    if seal:
        save(PIN, result)
    if json.loads(PIN.read_text()) != result:
        raise ValueError("Changed assessment decision")
    return result


def comparison(record):
    models = MODELS[:3]
    rows = ["| Public sample | Nano 2.1 | Nano 2.2 | Raw Qwen3.5-4B (4-bit) |",
            "|---|---:|---:|---:|"]
    for key, label in zip(PUBLIC, ("Four suites", "Additional Python", "Original seven suites"), strict=True):
        group = record[key]
        values = [f'{group["counts"][m]}/{group["total"]}' for m in models]
        rows.append("| " + " | ".join([label, *values]) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seal", action="store_true", help="recount once and freeze the decision")
    mode.add_argument("--recount", action="store_true", help="recheck first responses and saved grades")
    parser.add_argument("--public", action="store_true", help="print the integrated comparison")
    args = parser.parse_args()
    decision_record = verify(seal=args.seal, recount=args.recount)
    print(comparison(json.loads(grades.REPORT.read_text())) if args.public else json.dumps(decision_record, indent=2))
