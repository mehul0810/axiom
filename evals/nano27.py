"""Score the two sealed samples and the public subset. Recount without executing code."""
import argparse
from collections import Counter
import json
from pathlib import Path

from evals import nano27_collect as collect, nano27_retention as retention, nano26 as previous
from evals import nano26_grades as grades, public, public_worker
from evals.nano12_controls import save
from evals.nano27_worker import BASE, KEY, STRICT, OLD, RAW, CAP, nano
from evals.nano27_collect import MODELS, QWEN, controls, old
from model.nano11.sources import digest

REPORT = Path(__file__).with_name("nano27_results.json")
VERDICTS = collect.CACHE/"verdicts.json"
COMPARISONS = dict(integrated=(BASE,KEY),strict=(BASE,STRICT),raw=(OLD,RAW),
                   vs_qwen=(QWEN,KEY),raw_vs_qwen=(QWEN,RAW))


def assemble(tasks,candidate,reference,restored):
    arms = {key:{} for key in MODELS}
    for key, earlier in ((BASE,old.worker.KEY),(OLD,old.worker.RAW),(QWEN,QWEN)):
        for name in old.PUBLIC:
            arms[key][name] = restored[earlier][name]
    for group,inputs in (("fresh",controls.read()),("confirm",reference)):
        old.partition(arms,{group:tasks[group]},inputs,(BASE,OLD,QWEN))
    old.partition(arms,tasks,candidate,collect.CANDIDATES)
    model,tok = retention.policy(),nano.Tokenizer()
    for group, cases in tasks.items():
        for key in MODELS:
            rows = arms[key][group]
            controls.nano24_controls.validate(cases,dict(model=key,cases=rows),key)
            for row in rows:
                if (any(type(row[k]) is not int for k in ("prompt_tokens","generation_tokens"))
                        or key in (RAW,OLD) and row["route"]!="language"):
                    raise ValueError("Incorrect raw route or token count")
        for i,case in enumerate(cases):
            ids = nano.prompt_ids(tok,case["prompt"],CAP)
            if any(arms[k][group][i]["prompt_tokens"]!=len(ids) for k in MODELS if k!=QWEN):
                raise ValueError("Context mismatch")
            offer = model.propose(tok.decode(ids[2:-1]))
            for k in retention.POLICIES:
                expected = retention.transition(model,tok,case,arms[BASE][group][i],offer,k)
                if expected!=arms[k][group][i]:
                    raise ValueError("First response differs from isolated replay")
    return arms


def submissions(tasks,arms):
    items = {}
    for group in old.PUBLIC:
        for key in MODELS:
            for case,row in zip(tasks[group],arms[key][group],strict=True):
                if case["suite"] in grades.nano19.CODE:
                    token = grades.nano19.sandbox_key(group,key,case,row)
                    items[token] = group,case,row["answer"]
    if len(items)!=46*len(MODELS):
        raise ValueError("Missing or duplicate submission")
    return items


def report(items,paired=False):
    rows = {key:[answers[key] for _,answers in items] for key in MODELS}
    result = dict(total=len(items),counts={k:sum(r["passed"] for r in v) for k,v in rows.items()})
    if paired:
        if (len({c["pair"] for c,_ in items})*2!=len(items)
                or any(a["pair"]!=b["pair"] for (a,_),(b,_) in zip(items[::2],items[1::2],strict=True))):
            raise ValueError("Wrong pair boundaries")
        pairs = {k:grades.nano19.paired_cases(v) for k,v in rows.items()}
        for v in pairs.values():
            for row,(case,_) in zip(v,items[::2],strict=True):
                row["id"]=case["pair"]
        result.update(pairs=len(items)//2,complete={k:sum(r["passed"] for r in v) for k,v in pairs.items()})
    for label,(a,b) in COMPARISONS.items():
        delta = grades._change(rows[a],rows[b],cluster=paired,track=a!=QWEN)
        if paired:
            delta["paired"] = grades._change(pairs[a],pairs[b],track=a!=QWEN)
        result[label] = delta
    return result


def score(tasks,arms,votes):
    if set(votes)!=set(submissions(tasks,arms)) or any(type(v) is not bool for v in votes.values()):
        raise ValueError("Incomplete isolated execution evidence")
    remaining = votes.copy()
    groups = {}
    for name,cases in tasks.items():
        grader = grades.nano23_grades.score if name in old.PUBLIC else grades.nano24_grades.fresh_score
        results = {}
        for key in MODELS:
            arm = grader(name,cases,key,arms[key][name],remaining)
            grades.gate.recount(cases,arm,regrade=False)
            results[key]=arm["cases"]
        items = []
        for i,case in enumerate(cases):
            answers = {k:results[k][i] for k in MODELS}
            seen = {}
            for row in answers.values():
                if seen.setdefault(row["answer"],row["passed"]) != row["passed"]:
                    raise ValueError("Different verdict for equal answers")
            items.append((case,answers))
        groups[name]=items
    if remaining:
        raise ValueError("Unused execution evidence")
    known = [item for k in old.PUBLIC for item in groups[k]]
    scores = dict(public=report(known),categories={suite:report([i for i in known if i[0]["suite"]==suite])
                                                for suite in public.SUITES})
    for key in ("fresh","confirm"):
        items = groups[key]
        result = report(items,True)
        result["tasks"] = {k:report([item for item in items if item[0]["task"]==k],k=="language")
                           for k in ("extraction","calculation","language")}
        result["mixed"] = report([item for item in items if item[0]["section"]=="mixed"],True)
        result["routes"] = {k:dict(Counter(r[k]["route"] for _,r in items)) for k in (BASE,KEY,STRICT)}
        scores[key]=result
    return scores


def diagnostic(tasks,arms):
    """Attribute first-answer changes without crediting proposals blocked by a guard."""
    model,tok = retention.policy(),nano.Tokenizer()
    result = {}
    for group in ("fresh","confirm"):
        counts = {}
        for i,case in enumerate(tasks[group]):
            ids = nano.prompt_ids(tok,case["prompt"],CAP)
            offer = model.propose(tok.decode(ids[2:-1]))
            before,after = (arms[k][group][i] for k in (BASE,KEY))
            bucket = counts.setdefault(case["task"],Counter())
            bucket["questions"] += 1
            if not offer:
                continue
            bucket["proposals"] += 1
            correct = grades.unseen22.grade(case,offer.answer)
            prior = grades.unseen22.grade(case,before["answer"])
            bucket["correct"] += correct
            bucket["changed"] += before!=after
            bucket["blocked_improvements"] += before==after and correct and not prior
            bucket["protected_successes"] += before==after and prior and not correct
        result[group] = counts
    return result


def decision(scores,logs,raw):
    result = {}
    for label,key in (("integrated",KEY),("strict",STRICT),("raw",RAW)):
        checks = dict(public=scores["public"][label]["losses"]==0,
                      categories=all(s[label]["delta_pp"]>=0 for s in scores["categories"].values()))
        for group in ("fresh","confirm"):
            s = scores[group][label]
            checks[group] = s["gains"]>0 and s["losses"]==0 and s["paired"]["delta_pp"]>0
        if key==RAW:
            checks["historical"] = raw["total"]==2176 and raw["losses"]==0
        else:
            checks["historical"] = all(logs[key][k]["total"]==n and
                logs[key][k]["losses"]==logs[key][k]["pending"]==0 for k,n in (("history",6029),("recent",600)))
        result[label]=dict(checks=checks,passed=all(checks.values()))
    return dict(result,promote=False)


def exposure(tasks):
    """Check both questions and completions, including explanatory sentences."""
    repeat = tasks["confirm"]
    if ([c["section"] for c in repeat]!=["mixed"]*60+["language"]*40
            or any(not c["expected"].isascii() or not c["expected"].isdigit() for c in repeat[:60])
            or sum(c["expected"]=="unknown" for c in repeat[60:])!=4):
        raise ValueError("Confirmation sections or labels are inconsistent")
    prepare = collect.prepare
    pool,_ = prepare.read()
    pool["probes"] = list(collect.diagnostics.examples())
    texts = {prepare.normal(s) for group in pool.values() for _,q,a in group for s in (q,a)}
    held = prepare.Filter(texts)
    counts = {name:sum(bool(held.matches(c["prompt"])) for c in tasks[name])
              for name in ("fresh","confirm")}
    if any(counts.values()):
        raise ValueError("Exposure in evaluation questions")
    return dict(texts=len(texts),digest=public.digest(sorted(texts)),matches=counts)


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    first = digest(collect.PINS)
    expected = {} if grade else json.loads(REPORT.read_text())
    if not grade and expected["first"]!=first:
        raise ValueError("First answers changed")
    tasks,candidate,reference,hits,history,runs = collect.read()
    audit = exposure(tasks)
    prior,parents,_,pins = old.read()
    restored = retention.recovery.apply(prior,parents)
    if any(public.digest(prior[k])!=public.digest(tasks[k]) for k in old.PUBLIC):
        raise ValueError("Public tasks changed")
    arms = assemble(tasks,candidate,reference,restored)
    raw = retention.raw(pins,hits)
    logs = retention.integrated(history,runs,retention.recent(prior,restored),pins)
    items = submissions(tasks,arms)
    if grade and not VERDICTS.exists():
        print("Checking",len(items),"code submissions",flush=True)
        save(VERDICTS,dict(first=first,**previous.verdicts(items)))
    sha = digest(VERDICTS) if grade else expected["verdicts"]
    cache = json.loads(public_worker.verified(VERDICTS,sha))
    if cache["first"]!=first:
        raise ValueError("Stale code verdicts")
    scores = score(tasks,arms,cache["answers"])
    baseline = json.loads(retention.recovery.REPORT.read_text())["public"]
    for key,prior_key in ((BASE,old.worker.KEY),(OLD,old.worker.RAW),(QWEN,QWEN)):
        if (scores["public"]["counts"][key]!=baseline["counts"][prior_key] or
                any(s["counts"][key]!=baseline["suites"][prior_key].get(k,0)
                    for k,s in scores["categories"].items())):
            raise ValueError("Public control failed to reproduce")
    if digest(collect.PINS)!=first or raw["before"]!=1057:
        raise ValueError("Changed first record or retention baseline")
    files = collect.prepare.old.files([Path(__file__),Path(retention.__file__),Path(previous.__file__)])
    record = dict(first=first,files=files,exposure=audit,verdicts=sha,submissions=len(items),distinct=cache["distinct"],
                  scores=scores,history=logs,raw=raw,diagnostic=diagnostic(tasks,arms),
                  decision=decision(scores,logs,raw))
    if grade:
        save(REPORT,record)
    if json.loads(REPORT.read_text())!=record:
        raise ValueError("Recount disagrees")
    for name in ("public","fresh","confirm"):
        print(name,scores[name]["counts"])
    print(record["decision"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grade",action="store_true",help="grade sealed submissions once")
    assess(parser.parse_args().grade)
