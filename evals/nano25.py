"""Score the two new sets once. Count every changed decision against the retained path."""
import argparse
from collections import Counter
import json
from pathlib import Path

from evals import nano24_grades as grades, nano24_preserved as old, nano24_retention as retention
from evals import nano25_collect as collect, nano25_controls as controls, public_worker, unseen22
from evals.nano12_controls import save
from evals.nano25_collect import KEY,RAW,FRESH
from evals.nano25_parent import BASE,KEEP,OLD
from model.nano11.sources import digest

QWEN = controls.QWEN
REPORT = Path(__file__).with_name("nano25_results.json")
VERDICTS = controls.CACHE/"grades.json"


def joined(groups,actions,raw):
    controls_by_model = controls.read()
    result = {}
    for i,name in enumerate(FRESH):
        cases = groups[name]
        part = slice(i*40,(i+1)*40)
        runs = {k:v["cases"][part] for k,v in controls_by_model.items()}
        runs[RAW] = raw[part]
        old.match(cases,actions[name],runs[KEEP])
        for k,rows in runs.items():
            if k!=QWEN and any(r["prompt_tokens"]!=b["prompt_tokens"]
                               for r,b in zip(rows,runs[KEEP],strict=True)):
                raise ValueError("Different Axiom contexts")
        result[name] = runs
    return result


def submissions(groups,arms):
    for name,runs in arms.items():
        for model,rows in runs.items():
            for c,r in zip(groups[name],rows,strict=True):
                if c["suite"]=="implementation":
                    yield grades.nano19.sandbox_key(name,model,c,r),c,r["answer"]


def delta(before,after):
    lost = [a["id"] for a,b in zip(before,after,strict=True) if a["passed"] and not b["passed"]]
    return dict(lost_ids=lost,**grades.delta(before,after))


def fresh_score(name,cases,runs,actions,votes):
    arms = {k:grades.fresh_score(name,cases,k,rows,votes) for k,rows in runs.items()}
    changes = [dict(id=row["id"],prompt_tokens=row["prompt_tokens"],**row["after"])
               if "after" in row else row for row in actions]
    arms[KEY] = grades.fresh_score(name,cases,KEY,changes,{},arms[KEEP]["cases"])
    for arm in arms.values():
        grades.gate.recount(cases,arm,regrade=False)
    for rows in zip(*(a["cases"] for a in arms.values()),strict=True):
        answers = {}
        for r in rows:
            if answers.setdefault(r["answer"],r["passed"])!=r["passed"]:
                raise ValueError("Inconsistent verdicts")
    pairs = {k:grades.nano19.paired_cases(a["cases"]) for k,a in arms.items()}
    return dict(total=len(cases),counts={k:a["passed"] for k,a in arms.items()},
                suites={k:a["scores"] for k,a in arms.items()},
                complete={k:sum(r["passed"] for r in p) for k,p in pairs.items()},
                integrated=delta(arms[KEEP]["cases"],arms[KEY]["cases"]),
                vs_primary=delta(arms[BASE]["cases"],arms[KEY]["cases"]),
                raw=delta(arms[OLD]["cases"],arms[RAW]["cases"]),
                routes=dict(Counter(a["route"] for a in actions)))


def losses(groups,actions,verdicts,blind):
    for name,cases in groups.items():
        if name in FRESH or name=="extra":
            continue
        scorer = grades.fresh_score if name in (*grades.FRESH,"confirmation") else grades.previous.score
        for c,r in zip(cases,actions[name],strict=True):
            if "after" in r:
                def passed(side):
                    row = dict(id=c["id"],prompt_tokens=r["prompt_tokens"],**r[side])
                    return scorer(name,[c],KEY,[row],{})["passed"]
                if passed("before") and not passed("after"):
                    yield name,c["id"]
    for k,c,r in retention.prior.changed(groups["extra"],actions["extra"]):
        if "previous" in c:
            if r["after"]["answer"]==c["previous"]:
                continue
            before,after = c["passed"],blind[k]["after"]
        else:
            before,after = verdicts[k]["before"],verdicts[k]["after"]
        if before and not after:
            yield c["group"],c["id"]


def regression(groups,actions,verdicts,blind):
    # Changes are disjoint from all earlier 2.4-preserved edits (collect.validate).
    # Therefore the original, checked 2.3 draft is the immediate baseline at
    # every changed position. Use only the resulting deltas, never synthetic totals.
    archived = old.read()
    original = {k:groups[k] for k in grades.SIZES}
    measurements = old.primary(original,actions)
    measurements["confirmation"] = old.confirmation(groups["confirmation"],actions["confirmation"])
    result = old.summarize(measurements,groups["extra"],actions["extra"],verdicts,blind)
    changes = {name:{k:r.get(k,0) for k in ("total","rerouted","gains","losses","pending")}
               for name,r in result["groups"].items()}
    if result["total"]!=5869 or archived["pending"] or archived["losses"]:
        raise ValueError("Unverified retention baseline")
    prior = json.loads(grades.REPORT.read_text())
    suites = {k:Counter() for k in (BASE,KEY,QWEN)}
    for name in old.PUBLIC:
        if archived["groups"][name]["rerouted"] or prior[name]["routes"]!={"inherit":len(groups[name])}:
            raise ValueError("Need distinct public baselines")
        for model in (BASE,QWEN):
            suites[model].update(prior[name]["suites"][model])
        suites[KEY].update(prior[name]["suites"][BASE])
        for c,r in zip(groups[name],actions[name],strict=True):
            if "after" in r:
                grader = grades.previous.holdout18 if name=="holdout" else grades.public.SUITES[c["suite"]]
                suites[KEY][c["suite"]] += int(grader.grade(c,r["after"]["answer"])) - int(grader.grade(c,r["before"]["answer"]))
    public = {k:sum(scores.values()) for k,scores in suites.items()}
    if public!={BASE:result["public"][old.BASE],KEY:result["public"][old.KEY],QWEN:result["public"][QWEN]}:
        raise ValueError("Public totals failed verification")
    summary = {k:result[k] for k in ("total","rerouted","gains","losses","pending")}
    lost = list(losses(groups,actions,verdicts,blind))
    if len(lost)!=summary["losses"]:
        raise ValueError("Unmatched loss IDs")
    return dict(**summary,groups=changes,public=public,suites=suites,lost_ids=lost)


def criteria(history,broad,reading):
    def improved(candidate,references):
        return all(reading[metric][candidate]>reading[metric][m]
                   for m in references for metric in ("counts","complete"))
    def retained(candidate,references):
        return all(broad[metric][candidate]>=broad[metric][m]
                   for m in references for metric in ("counts","complete"))
    return dict(integrated_retention=history["losses"]==history["pending"]==0,
                integrated_public=history["public"][KEY]>=history["public"][BASE],
                integrated_reading=improved(KEY,(BASE,KEEP)),integrated_broad=retained(KEY,(BASE,KEEP)),
                raw_reading=improved(RAW,(OLD,)),raw_broad=retained(RAW,(OLD,)))


def assess(grade=False):
    if grade and (VERDICTS.exists() or REPORT.exists()):
        raise FileExistsError("Do not grade twice")
    stamp = digest(collect.PINS)
    groups,record,raw,items = collect.read()
    archived = json.loads(old.REPORT.read_text())
    primary = json.loads(grades.REPORT.read_text())
    if (archived["pending"] or archived["losses"] or
            any(archived["groups"][name]["rerouted"] or
                primary[name]["routes"]!={"inherit":len(groups[name])} for name in old.PUBLIC)):
        raise ValueError("Cannot inherit prior public or retention controls")
    actions = record["actions"]
    prior = {} if grade else json.loads(REPORT.read_text())
    ratings = digest(collect.RATINGS) if grade and items else prior.get("ratings")
    reviews = json.loads(public_worker.verified(collect.RATINGS,ratings)) if items else []
    blind = retention.blind_grades(items,record["order"],reviews)
    arms = joined(groups,actions,raw)
    entries = list(submissions(groups,arms))
    keys = {k for k,_,_ in entries}
    if len(entries)!=120 or len(keys)!=len(entries):
        raise ValueError("Incomplete fresh code submissions")
    if grade:
        decisions = retention.automatic(groups["extra"],actions["extra"])
        code = {k:unseen22.grade(c,answer) for k,c,answer in entries}
        if digest(collect.PINS)!=stamp:
            raise ValueError("Changed decisions")
        save(VERDICTS,dict(code=code,earlier=decisions))
    checksum = digest(VERDICTS) if grade else prior["verdicts"]
    verdicts = json.loads(public_worker.verified(VERDICTS,checksum))
    votes = verdicts["code"]
    if set(votes)!=keys or any(type(v) is not bool for v in votes.values()):
        raise ValueError("Invalid code verdicts")
    fresh = {name:fresh_score(name,groups[name],arms[name],actions[name],votes) for name in FRESH}
    history = regression(groups,actions,verdicts["earlier"],blind)
    checks = criteria(history,*fresh.values())
    result = dict(first=stamp,ratings=ratings,verdicts=checksum,sandbox=len(keys),history=history,
                  fresh=fresh,criteria=checks,integrated_pass=all(v for k,v in checks.items() if k.startswith("integrated")))
    if (votes or digest(collect.PINS)!=stamp or digest(VERDICTS)!=checksum or
            collect.identity(groups)!=json.loads(collect.PINS.read_text())["identity"]):
        raise ValueError("Unused verdicts or changed evidence")
    if grade:
        save(REPORT,result)
    if result!=json.loads(REPORT.read_text()):
        raise ValueError("Unreproducible comparison")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["grade","recount"],nargs="?",default="recount")
    result = assess(parser.parse_args().action=="grade")
    print(result["history"]["public"],result["criteria"])
