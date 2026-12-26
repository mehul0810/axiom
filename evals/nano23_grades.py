"""Compare the preserved 2.2 preview, Nano 2.3 and raw Qwen on frozen first answers."""
import argparse
from collections import Counter
import json
from pathlib import Path

from evals import holdout18, holdout18_code, nano11_gate as gate, nano19, nano22 as pilot
from evals import nano22b as review, nano22b_grades as prior, nano22b_preserved as preserved
from evals import nano23_collect as collect, nano23_controls as controls, public, public_worker
from evals.nano12_controls import save
from model.nano11.sources import digest

HERE = Path(__file__).parent
VERDICTS = controls.CACHE/"grades.json"
GRADES = HERE/"nano23_sandbox.json"
REPORT = HERE/"nano23_results.json"
BASE, KEY, QWEN = controls.BASE, collect.KEY, controls.QWEN
SIZES = dict(prior.SIZES, independent=40)
PAIRED = dict(prior.PAIRED, independent=controls.unseen23)
CODE = (*nano19.CODE, "dev-program")


def evidence():
    paths = (Path(__file__), Path(collect.__file__), collect.PINS, controls.PINS,
             review.PIN, preserved.REPORT, prior.REPORT, prior.GRADES, prior.collect.PINS)
    return {p.name:digest(p) for p in paths}


def protected_arm(arms, proof):
    """Rebuild exactly the previously verified group, never a best-of-two score."""
    by_key = {arm["model"]:arm for arm in arms}
    original = by_key[prior.collect.PARENT]
    candidate = by_key[prior.collect.KEY]
    selected = by_key[proof["matches"]]
    headers = []
    changed = 0
    for before, row in zip(original["cases"], selected["cases"], strict=True):
        if before["route"] == "header":
            route = row["route"]
            changed += route == "phrases"
            headers.append(dict(answer=row["answer"], finish_reason=row["finish_reason"],
                                generation_tokens=row["generation_tokens"],
                                route="program" if route=="phrases" else route))
        elif any(row[k] != before[k] for k in ("route","answer","finish_reason","generation_tokens")):
            raise ValueError("Changed inherited response")
    expected = candidate if changed else original
    if (selected is not expected or changed not in (0,len(headers))
            or proof != dict(total=len(selected["cases"]), specialist=changed, headers=len(headers),
                             digest=public.digest(headers), matches=selected["model"], passed=selected["passed"],
                             **prior.delta(original["cases"], selected["cases"]))):
        raise ValueError("Unverified preserved preview")
    return dict(selected, model=BASE)


def baselines(groups):
    """Reconstruct all earlier response-level decisions from pinned records."""
    review.verify()
    proof = json.loads(preserved.REPORT.read_text())
    if proof["files"] != preserved.evidence() or proof["losses"] != 0:
        raise ValueError("Changed 2.2 replay")
    old, runs = prior.collect.runs()
    if any(public.digest(cases) != public.digest(groups[k]) for k,cases in old.items()):
        raise ValueError("Changed historical prompts or grading keys")
    runs["blind"].extend(prior.controls.read())
    history = prior.historical(old)
    record = json.loads(prior.REPORT.read_text())
    pins = json.loads(prior.GRADES.read_text())
    grades = json.loads(public_worker.verified(prior.VERDICTS, pins["sha256"]))
    if pins["first"] != prior.check_frozen(old) or pins["count"] != len(grades) or len(grades) != prior.COUNT:
        raise ValueError("Wrong historical verdicts")
    result = {}
    for name,cases in old.items():
        arms = runs[name]
        for arm in arms:
            pilot.score("blind" if name == "pilot" else name, cases, arm, grades)
        arms.extend(history.get(name, []))
        if prior.compare(name,cases,arms) != record[name]:
            raise ValueError("Changed 2.2 or Qwen score")
        result[name] = [protected_arm(arms,proof["groups"][name])] + [a for a in arms if a["model"]==QWEN]
    if grades:
        raise ValueError("Unused earlier grades")
    result["independent"] = controls.read()
    return result


def validate(groups, decisions, parents):
    if (set(groups) != set(decisions) or set(groups) != set(parents)
            or {k:len(rows) for k,rows in groups.items()} != SIZES):
        raise ValueError("Incomplete assessment")
    for name,cases in groups.items():
        if ([a["model"] for a in parents[name]] != ([BASE] if name in prior.DEV else [BASE,QWEN])
                or len({c["id"] for c in cases}) != len(cases)):
            raise ValueError("Duplicate IDs or different models")
        for c,r,b in zip(cases, decisions[name], parents[name][0]["cases"], strict=True):
            if (r["id"] != c["id"] or b["id"] != c["id"] or r["prompt_tokens"] != b["prompt_tokens"]
                    or r["route"] not in ("inherit","program","reading","writing","transform")):
                raise ValueError("Unmatched routing decision")
            if r["route"] == "inherit":
                if set(r) != {"id","route","prompt_tokens"}:
                    raise ValueError("Inheritance cannot replace the original response")
            elif b["route"] not in ("fallback","header"):
                raise ValueError("Direct 2.2 response was replaced")
            elif (not isinstance(r["answer"],str) or r["finish_reason"] not in ("stop","length")
                  or not 1 <= r["generation_tokens"] <= 384
                  or r["finish_reason"] == "length" and r["generation_tokens"] != 384):
                raise ValueError("Invalid candidate completion")


def submissions(groups, decisions, parents):
    """Old answers already have sandbox verdicts. Newly collected controls do not."""
    for name,cases in groups.items():
        runs = [(KEY, decisions[name])]
        if name == "independent":
            runs += [(a["model"],a["cases"]) for a in parents[name]]
        for model,rows in runs:
            for c,r in zip(cases, rows, strict=True):
                if c["suite"] in CODE and not (model == KEY and r["route"] == "inherit"):
                    yield nano19.sandbox_key(name,model,c,r), name, c, r


def grade_once(groups, decisions, parents, files):
    if any(f.exists() for f in (VERDICTS, GRADES, REPORT)):
        raise FileExistsError("Do not re-execute frozen submissions")
    grades = {}
    for key,name,c,r in submissions(groups,decisions,parents):
        if key in grades:
            raise ValueError("Duplicate submission")
        if name == "dev-program":
            ok = r["finish_reason"] == "stop" and pilot.executed(r["answer"], c["expected"], c["probes"])
        else:
            grader = (PAIRED[name] if name in PAIRED else holdout18_code if name=="code"
                      else public.SUITES[c["suite"]])
            ok = grader.grade(c,r["answer"])
        if type(ok) is not bool:
            raise ValueError("Invalid verdict")
        grades[key] = ok
    if files != evidence():
        raise ValueError("Changed grading inputs")
    save(VERDICTS, grades)
    save(GRADES, dict(files=files,count=len(grades),sha256=digest(VERDICTS)))


def score(name,cases,model,rows,grades,baseline=None):
    scored = []
    totals = Counter()
    for i,(c,r) in enumerate(zip(cases,rows,strict=True)):
        suite = c["suite"]
        if baseline is not None and r["route"] == "inherit":
            row = dict(baseline[i],route="inherit")
            ok = row["passed"]
        else:
            row = dict(r)
            if suite in CODE:
                ok = grades.pop(nano19.sandbox_key(name,model,c,r))
            elif name in prior.DEV:
                ok = r["finish_reason"] == "stop" and r["answer"] == c["expected"]
            else:
                grader = (PAIRED[name] if name in PAIRED else holdout18 if name=="holdout"
                          else public.SUITES[suite])
                ok = grader.grade(c,r["answer"])
        scored.append(dict(row, suite=suite, passed=ok, prompt_sha256=public.digest(c["prompt"])))
        totals[suite] += ok
    return dict(model=model,cases=scored,scores=dict(totals),passed=sum(totals.values()))


def compare(name,cases,arms):
    for arm in arms:
        gate.recount(cases,arm,regrade=False)
    rows = {a["model"]:a["cases"] for a in arms}
    before,after = rows[BASE],rows[KEY]
    for items in zip(*rows.values(),strict=True):
        verdicts = {}
        for r in items:
            if verdicts.setdefault((r["answer"],r["finish_reason"]),r["passed"]) != r["passed"]:
                raise ValueError("Inconsistent verdict on identical responses")
    result = dict(total=len(cases), counts={a["model"]:a["passed"] for a in arms},
                  suites={a["model"]:a["scores"] for a in arms}, vs_parent=prior.delta(before,after),
                  routes=dict(Counter(r["route"] for r in after)),
                  correct_by_route=dict(Counter(r["route"] for r in after if r["passed"])))
    if name in PAIRED or name in prior.DEV:
        pairs = {k:nano19.paired_cases(v) for k,v in rows.items()}
        result["complete"] = {k:sum(r["passed"] for r in v) for k,v in pairs.items()}
        result["paired_vs_parent"] = prior.delta(pairs[BASE],pairs[KEY])
    return result


def assess(grade=False):
    files = evidence()
    groups, decisions = collect.read()
    parents = baselines(groups)
    validate(groups, decisions, parents)
    if grade:
        grade_once(groups, decisions, parents, files)
    stamp = digest(GRADES)
    pins = json.loads(GRADES.read_text())
    grades = json.loads(public_worker.verified(VERDICTS, pins["sha256"]))
    keys = {key for key,*_ in submissions(groups,decisions,parents)}
    if (pins["files"] != files or pins["count"] != len(grades) or keys != set(grades)
            or any(type(v) is not bool for v in grades.values())):
        raise ValueError("Incomplete or mismatched sandbox evidence")
    result = dict(files={**files,GRADES.name:stamp}, sandbox=len(grades))
    for name,cases in groups.items():
        arms = parents[name]
        if name == "independent":
            arms = [score(name,cases,a["model"],a["cases"],grades) for a in arms]
        candidate = score(name,cases,KEY,decisions[name],grades,arms[0]["cases"])
        result[name] = compare(name,cases,[arms[0],candidate,*arms[1:]])
    if grades or files != evidence() or digest(GRADES) != stamp:
        raise ValueError("Unconsumed verdicts or changed inputs")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grade",action="store_true",help="one-time isolated execution of new code answers")
    result = assess(parser.parse_args().grade)
    if not REPORT.exists():
        save(REPORT,result)
    if result != json.loads(REPORT.read_text()):
        raise ValueError("Changed assessment")
    print(json.dumps(result["independent"],indent=2))
