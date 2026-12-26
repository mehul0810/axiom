"""Score the frozen balanced experiment. Only --grade executes new code answers."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path

from evals import holdout18_code, nano11_gate as gate, nano19, nano21, nano22 as pilot
from evals import nano22_controls, nano22b_collect as collect, nano22b_controls as controls
from evals import public, public_worker, unseen22b
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano21 import coding

HERE = Path(__file__).parent
VERDICTS = controls.CACHE / "grades.json"
GRADES = HERE / "nano22b_sandbox.json"
REPORT = HERE / "nano22b_results.json"
DEV = ("dev-instruction", "dev-program")
PAIRED = dict(nano21.PAIRED, blind=unseen22b, pilot=pilot.unseen22)
SIZES = dict(zip(pilot.HISTORY, (57, 16, 70, 48, 60, 40), strict=True),
             **dict.fromkeys(DEV, 120), blind=40, pilot=40)
PARENTS = {collect.KEY: collect.PARENT, collect.RAW: collect.BASE, collect.REPEAT: collect.BASE}
# New arms on 102 historical and 20 prior pilot coding tasks, six arms on
# 20 fresh coding tasks and five on 120 development programs.
COUNT = 3 * (102 + 20) + 6 * 20 + 5 * 120


def check_frozen(groups):
    if {k: len(v) for k, v in groups.items()} != SIZES:
        raise ValueError("Unexpected assessment sizes")
    pins = json.loads(collect.PINS.read_text())
    if pins["identity"] != collect.identity(groups):
        raise ValueError("Changed assessment protocol")
    return digest(collect.PINS)


def grade_once(groups, runs):
    if any(path.exists() for path in (VERDICTS, GRADES, REPORT)):
        raise FileExistsError("Already graded")
    first = check_frozen(groups)
    decisions = {}
    for name, cases in groups.items():
        for arm in runs[name]:
            for c, r in zip(cases, arm["cases"], strict=True):
                if c["suite"] not in (*nano19.CODE, "dev-program"):
                    continue
                # Both 2.2 packets use the original blind grader. Their distinct
                # ids separate their sandbox keys and preserve the original keys.
                key = nano19.sandbox_key("blind" if name == "pilot" else name, arm["model"], c, r)
                if key in decisions:
                    raise ValueError("Repeated submission")
                if name == "dev-program":
                    ok = r["finish_reason"] == "stop" and pilot.executed(
                        r["answer"], c["expected"], c["probes"])
                else:
                    grader = (PAIRED[name] if name in PAIRED else holdout18_code if name == "code"
                              else public.SUITES[c["suite"]])
                    ok = grader.grade(c, r["answer"])
                decisions[key] = ok
    if (len(decisions) != COUNT or any(type(x) is not bool for x in decisions.values())
            or check_frozen(groups) != first):
        raise ValueError("Incomplete grades or changed first answers")
    save(VERDICTS, decisions)
    save(GRADES, dict(count=COUNT, first=first, sha256=digest(VERDICTS)))


def code_metrics(cases, rows):
    totals = Counter(function_names=0, signatures=0, guard=0, guarded_execution=0)
    for c, r in zip(cases, rows, strict=True):
        expected = c["expected"]
        accepted = coding.valid(r["answer"], expected.splitlines()[0])
        totals["guard"] += accepted
        totals["guarded_execution"] += accepted and r["passed"]
        if pilot.exact_name(r["answer"], expected):
            totals["function_names"] += 1
            fn = ast.parse(r["answer"]).body[0]
            ref = ast.parse(expected).body[0]
            totals["signatures"] += not fn.decorator_list and ast.dump(fn.args) == ast.dump(ref.args)
    return dict(totals)


def delta(before, after):
    change = gate.paired(before, after)
    return dict(gains=change["wins"], losses=change["losses"])


def compare(name, cases, arms):
    rows = {a["model"]: a["cases"] for a in arms}
    keys = set(PARENTS) | set(PARENTS.values())
    if name not in DEV:
        keys.add(controls.QWEN)
    if set(rows) != keys or len(arms) != len(keys):
        raise ValueError("Incomplete model comparison")
    for items in zip(*rows.values(), strict=True):
        lengths = {r["prompt_tokens"] for k, r in zip(rows, items, strict=True) if k != controls.QWEN}
        if len(lengths) != 1:
            raise ValueError("Different Nano prompts")
        verdicts = {}
        for r in items:
            if verdicts.setdefault((r["answer"], r["finish_reason"]), r["passed"]) != r["passed"]:
                raise ValueError("Inconsistent verdict on identical answers")
    result = dict(total=len(cases), counts={a["model"]: a["passed"] for a in arms},
                  suites={a["model"]: a["scores"] for a in arms},
                  versus_parent={k: delta(rows[p], rows[k]) for k, p in PARENTS.items()},
                  versus_repeat=delta(rows[collect.REPEAT], rows[collect.RAW]))
    integrated = rows[collect.KEY]
    result["routes"] = dict(Counter(r["route"] for r in integrated))
    result["correct_by_route"] = dict(Counter(r["route"] for r in integrated if r["passed"]))
    if name in PAIRED or name in DEV:
        pairs = {k: nano19.paired_cases(v) for k, v in rows.items()}
        result["complete"] = {k: sum(r["passed"] for r in v) for k, v in pairs.items()}
        result["paired_vs_parent"] = {k: delta(pairs[p], pairs[k]) for k, p in PARENTS.items()}
        result["paired_vs_repeat"] = delta(pairs[collect.REPEAT], pairs[collect.RAW])
    if name == "dev-program":
        for k, v in rows.items():
            for metric, count in code_metrics(cases, v).items():
                result.setdefault(metric, {})[k] = count
    return result


def historical(groups):
    """Recount 2.1 and Qwen from their own saved grades without executing submissions."""
    prior = json.loads(nano21.RESULTS.read_text())
    pin = nano21.worker.checked()
    if nano21.assessment(pin) != prior:
        raise ValueError("Changed 2.1 assessment")
    saved, grades20, grades19, grades18 = map(nano21.prior_grades,
        (nano21, nano21.reference, nano19, nano21.trial))
    history = {}
    for name in pilot.HISTORY:
        cases = groups[name]
        arms = nano21.inputs(name, cases, pin)
        for arm in arms:
            pilot.score(name, cases, arm, saved)
        if name != "new":
            arms.extend(nano21.previous_arms(name, cases, grades20, grades19, grades18))
        if nano21.summarize(name, cases, arms) != prior[name]:
            raise ValueError("Changed historical comparison")
        history[name] = [a for a in arms if a["model"] in (collect.PARENT, collect.BASE, controls.QWEN)]
    if saved or grades20:
        raise ValueError("Unused historical verdicts")
    # The pilot already graded these same three controls under the name 'blind'.
    checks = json.loads(pilot.GRADES.read_text())
    if (checks["first"] != digest(pilot.collect.PINS)
            or digest(pilot.GRADES) != json.loads(pilot.REPORT.read_text())["files"][pilot.GRADES.name]):
        raise ValueError("Changed pilot evidence")
    original = json.loads(public_worker.verified(pilot.VERDICTS, checks["sha256"]))
    history["pilot"] = nano22_controls.read()
    for arm in history["pilot"]:
        pilot.score("blind", groups["pilot"], arm, original)
    if len(original) != checks["count"] - 60:
        raise ValueError("Incomplete pilot controls")
    return history


def assess(grade=False):
    groups, runs = collect.runs()
    first = check_frozen(groups)
    runs["blind"].extend(controls.read())
    history = historical(groups)
    if grade:
        grade_once(groups, runs)
    pins = json.loads(GRADES.read_text())
    decisions = json.loads(public_worker.verified(VERDICTS, pins["sha256"]))
    if pins["first"] != first or pins["count"] != COUNT or len(decisions) != COUNT:
        raise ValueError("Mismatched sandbox records")
    files = (Path(__file__), collect.PINS, controls.PINS, GRADES, pilot.GRADES, nano21.RESULTS)
    report = dict(files={p.name: digest(p) for p in files})
    for name, cases in groups.items():
        arms = runs[name]
        for arm in arms:
            pilot.score("blind" if name == "pilot" else name, cases, arm, decisions)
        arms.extend(history.get(name, []))
        report[name] = compare(name, cases, arms)
    if decisions or first != check_frozen(groups) or report["files"] != {p.name: digest(p) for p in files}:
        raise ValueError("Unused grades or changed evidence")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grade", action="store_true", help="one-time isolated grading")
    report = assess(parser.parse_args().grade)
    if not REPORT.exists():
        save(REPORT, report)
    if report != json.loads(REPORT.read_text()):
        raise ValueError("Changed assessment")
    print(json.dumps(report["blind"], indent=2))


if __name__ == "__main__":
    main()
