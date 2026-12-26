"""Recount the 2.3 baseline and grade the integrated and raw 2.4 first answers."""
import argparse
from collections import Counter
import json
from pathlib import Path

from evals import holdout18_code, nano11_gate as gate, nano19, nano22 as pilot
from evals import nano23_grades as previous, nano24_collect as collect, nano24_controls as controls
from evals import public, public_worker, unseen22
from evals.nano12_controls import save
from evals.nano22b_grades import DEV, delta
from model.nano11.sources import digest

HERE = Path(__file__).parent
VERDICTS = controls.CACHE/"grades.json"
GRADES = HERE/"nano24_sandbox.json"
REPORT = HERE/"nano24_results.json"
BASE, OLD_RAW, QWEN = controls.BASE, controls.RAW, controls.QWEN
KEY, RAW = collect.KEY, collect.RAW
FRESH = ("broad","reading")
SIZES = {**previous.SIZES, **dict.fromkeys(FRESH,40)}


def evidence():
    paths = (Path(__file__), Path(collect.__file__), collect.PINS, controls.PINS,
             Path(previous.__file__), previous.REPORT, previous.GRADES, previous.collect.PINS)
    return {p.name:digest(p) for p in paths}


def historical(groups):
    """Recover 2.3's exact underlying routes, including direct answers inherited from 2.2."""
    old, actions = previous.collect.read()
    if any(public.digest(cases)!=public.digest(groups[name]) for name,cases in old.items()):
        raise ValueError("Changed historical tasks")
    arms = previous.baselines(old)
    previous.validate(old,actions,arms)
    files = previous.evidence()
    pins = json.loads(previous.GRADES.read_text())
    grades = json.loads(public_worker.verified(previous.VERDICTS,pins["sha256"]))
    if (pins["files"]!=files or pins["count"]!=len(grades)
            or set(grades)!={k for k,*_ in previous.submissions(old,actions,arms)}
            or any(type(v) is not bool for v in grades.values())):
        raise ValueError("Changed 2.3 code verdicts")
    record = dict(files={**files,previous.GRADES.name:digest(previous.GRADES)},sandbox=len(grades))
    result = {}
    for name,cases in old.items():
        parents = arms[name]
        if name=="independent":
            parents = [previous.score(name,cases,a["model"],a["cases"],grades) for a in parents]
        if any(r["route"]!="inherit" for r in actions[name]):
            raise ValueError("Cannot reuse 2.2 answers after a changed 2.3 decision")
        old_arm = parents[0]
        candidate = previous.score(name,cases,BASE,actions[name],grades,old_arm["cases"])
        record[name] = previous.compare(name,cases,[old_arm,candidate,*parents[1:]])
        # The 2.3 report labels every row 'inherit'. Keep the actual 2.2 route
        # for the direct-answer guard instead of treating inheritance as fallback.
        result[name] = [dict(old_arm,model=BASE),*parents[1:]]
    if grades or record!=json.loads(previous.REPORT.read_text()) or previous.evidence()!=files:
        raise ValueError("Cannot reproduce 2.3 scores")
    return result


def baselines(groups):
    parents = historical(groups)
    fresh = controls.packets()
    runs = controls.controls()
    start = 0
    for name in FRESH:
        if public.digest(groups[name])!=public.digest(fresh[name]):
            raise ValueError("Changed independent tasks")
        end = start+len(groups[name])
        parents[name] = [dict(model=k,cases=runs[k]["cases"][start:end]) for k in (BASE,QWEN,OLD_RAW)]
        start = end
    return parents


def validate(groups,decisions,raw,parents):
    if ({name:len(cases) for name,cases in groups.items()}!=SIZES or set(decisions)!=set(groups)
            or set(raw)!=set(FRESH) or set(parents)!=set(groups)):
        raise ValueError("Incomplete comparison")
    for name,cases in groups.items():
        expected = [BASE] if name in DEV else [BASE,QWEN]
        if name in FRESH:
            expected.append(OLD_RAW)
        if [a["model"] for a in parents[name]]!=expected or len({c["id"] for c in cases})!=len(cases):
            raise ValueError("Duplicate cases or wrong models")
        first = parents[name][0]["cases"]
        for c,r,b in zip(cases,decisions[name],first,strict=True):
            if (b["id"]!=c["id"] or r["id"]!=c["id"] or r["prompt_tokens"]!=b["prompt_tokens"]
                    or r["route"] not in ("inherit","span")):
                raise ValueError("Unmatched decision")
            if r["route"]=="inherit":
                if set(r)!={"id","route","prompt_tokens"}:
                    raise ValueError("Unexpected response on an inherited path")
            elif b["route"]!="fallback":
                raise ValueError("Changed direct 2.3 response")
        controls.validate(cases,dict(model=KEY,cases=[
            b if r["route"]=="inherit" else r for b,r in zip(first,decisions[name],strict=True)]),KEY)
        if name in FRESH:
            controls.validate(cases,dict(model=RAW,cases=raw[name]),RAW)
            for b,o,r in zip(first,parents[name][-1]["cases"],raw[name],strict=True):
                if (o["route"]!="language" or r["route"]!="language"
                        or not b["prompt_tokens"]==o["prompt_tokens"]==r["prompt_tokens"]):
                    raise ValueError("Unmatched raw generator")


def submissions(groups,decisions,raw,parents):
    """Only newly executed paths can need new isolated code verdicts."""
    for name,cases in groups.items():
        runs = [(KEY,decisions[name])]
        if name in FRESH:
            runs.extend((a["model"],a["cases"]) for a in parents[name])
            runs.append((RAW,raw[name]))
        for model,rows in runs:
            for case,row in zip(cases,rows,strict=True):
                if case["suite"] in previous.CODE and not (model==KEY and row["route"]=="inherit"):
                    yield nano19.sandbox_key(name,model,case,row), name, case, row


def grade_once(groups,decisions,raw,parents,files):
    if any(p.exists() for p in (VERDICTS,GRADES,REPORT)):
        raise FileExistsError("Do not re-execute frozen submissions")
    grades = {}
    for key,name,case,row in submissions(groups,decisions,raw,parents):
        if key in grades:
            raise ValueError("Duplicate submission")
        if name=="dev-program":
            ok = row["finish_reason"]=="stop" and pilot.executed(row["answer"],case["expected"],case["probes"])
        else:
            grader = (unseen22 if name in FRESH else previous.PAIRED[name] if name in previous.PAIRED
                      else holdout18_code if name=="code" else public.SUITES[case["suite"]])
            ok = grader.grade(case,row["answer"])
        if type(ok) is not bool:
            raise ValueError("Invalid sandbox verdict")
        grades[key] = ok
    if evidence()!=files:
        raise ValueError("Changed evaluation inputs")
    save(VERDICTS,grades)
    save(GRADES,dict(files=files,count=len(grades),sha256=digest(VERDICTS)))


def fresh_score(name,cases,model,rows,grades,baseline=None):
    scored = []
    scores = Counter()
    for i,(c,r) in enumerate(zip(cases,rows,strict=True)):
        if baseline is not None and r["route"]=="inherit":
            row = dict(baseline[i],route="inherit")
        else:
            ok = (grades.pop(nano19.sandbox_key(name,model,c,r)) if c["suite"]=="implementation"
                  else unseen22.grade(c,r["answer"]))
            row = dict(r,suite=c["suite"],passed=ok,prompt_sha256=public.digest(c["prompt"]))
        scored.append(row)
        scores[c["suite"]] += row["passed"]
    return dict(model=model,cases=scored,scores=dict(scores),passed=sum(scores.values()))


def compare(name,cases,arms):
    for arm in arms:
        gate.recount(cases,arm,regrade=False)
    rows = {a["model"]:a["cases"] for a in arms}
    for answers in zip(*rows.values(),strict=True):
        verdicts = {}
        for r in answers:
            if verdicts.setdefault((r["answer"],r["finish_reason"]),r["passed"])!=r["passed"]:
                raise ValueError("Inconsistent verdict on identical responses")
    result = dict(total=len(cases),counts={a["model"]:a["passed"] for a in arms},
                  suites={a["model"]:a["scores"] for a in arms},vs_parent=delta(rows[BASE],rows[KEY]),
                  routes=dict(Counter(r["route"] for r in rows[KEY])),
                  correct_by_route=dict(Counter(r["route"] for r in rows[KEY] if r["passed"])))
    if name in FRESH or name in previous.PAIRED or name in DEV:
        pairs = {k:nano19.paired_cases(v) for k,v in rows.items()}
        result["complete"] = {k:sum(r["passed"] for r in v) for k,v in pairs.items()}
        result["paired_vs_parent"] = delta(pairs[BASE],pairs[KEY])
        if name in FRESH:
            result["raw_vs_parent"] = delta(rows[OLD_RAW],rows[RAW])
            result["raw_paired_vs_parent"] = delta(pairs[OLD_RAW],pairs[RAW])
    return result


def assess(grade=False):
    files = evidence()
    groups,decisions,raw = collect.read()
    parents = baselines(groups)
    validate(groups,decisions,raw,parents)
    if grade:
        grade_once(groups,decisions,raw,parents,files)
    stamp = digest(GRADES)
    pins = json.loads(GRADES.read_text())
    grades = json.loads(public_worker.verified(VERDICTS,pins["sha256"]))
    keys = {k for k,*_ in submissions(groups,decisions,raw,parents)}
    if (pins["files"]!=files or pins["count"]!=len(grades) or set(grades)!=keys
            or any(type(v) is not bool for v in grades.values())):
        raise ValueError("Incomplete or changed code verdicts")
    result = dict(files={**files,GRADES.name:stamp},sandbox=len(grades))
    for name,cases in groups.items():
        arms = parents[name]
        if name in FRESH:
            arms = [fresh_score(name,cases,a["model"],a["cases"],grades) for a in arms]
            arms.append(fresh_score(name,cases,RAW,raw[name],grades))
            score = fresh_score
        else:
            score = previous.score
        candidate = score(name,cases,KEY,decisions[name],grades,arms[0]["cases"])
        result[name] = compare(name,cases,[arms[0],candidate,*arms[1:]])
    if grades or evidence()!=files or digest(GRADES)!=stamp:
        raise ValueError("Unused verdicts or changed assessment inputs")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grade",action="store_true",help="once-only isolated grading of new code")
    result = assess(grade=parser.parse_args().grade)
    if not REPORT.exists():
        save(REPORT,result)
    if json.loads(REPORT.read_text())!=result:
        raise ValueError("Changed assessment")
    print(json.dumps({k:result[k] for k in FRESH},indent=2))
