"""Paired scoring of sealed first answers. Code execution only with --grade."""
import argparse
from collections import Counter
import json
from pathlib import Path

from evals import nano26 as execution,nano26_grades as grades, nano27 as baseline
from evals import nano28_collect as collect,nano28_retention as retention,public,public_worker
from evals.nano12_controls import save
from evals.nano28_collect import MODELS,QWEN,controls,old,prev,runtime
from evals.nano28_worker import BASE,OLD,KEY,RAW,CAP,nano
from model.nano11.sources import digest

REPORT = Path(__file__).with_name("nano28_results.json")
VERDICTS = collect.CACHE/"verdicts.json"
COMPARISONS = dict(integrated=(BASE,KEY),raw=(OLD,RAW),vs_qwen=(QWEN,KEY),raw_vs_qwen=(QWEN,RAW))


def assemble(tasks,candidate,reference,model):
    arms = {k:dict(reference.get(k,{})) for k in MODELS}
    for name in controls.SAMPLES:
        old.partition(arms,{name:tasks[name]},controls.read(name),controls.BASES)
    old.partition(arms,tasks,candidate,collect.CANDIDATES)
    tok = nano.Tokenizer()
    coverage = {}
    for name,cases in tasks.items():
        for key in MODELS:
            rows = arms[key][name]
            controls.validate(cases,dict(model=key,cases=rows),key)
            if any(type(r["prompt_tokens"]) is not int or type(r["generation_tokens"]) is not int
                   or key in (OLD,RAW) and r["route"]!="language" for r in rows):
                raise ValueError("Invalid token counts or generator route")
        by_task = {}
        for i,c in enumerate(cases):
            ids = nano.prompt_ids(tok,c["prompt"],CAP)
            if any(arms[k][name][i]["prompt_tokens"]!=len(ids) for k in MODELS if k!=QWEN):
                raise ValueError("Prompt changed between models")
            before,after = (arms[k][name][i] for k in (BASE,KEY))
            offer = model.propose(tok.decode(ids[2:-1]))
            if retention.transition(model,tok,c,before,offer,CAP)!=after:
                raise ValueError("Isolated response did not reproduce")
            stats = by_task.setdefault(c.get("task","public"),Counter())
            stats["total"]+=1
            if offer:
                stats["proposals"]+=1
                stats["changes"]+=int(before!=after)
                if name in controls.SAMPLES:
                    stats["correct_proposals"]+=int(grades.unseen22.grade(c,offer.value))
        coverage[name]=by_task
    return arms,coverage


def submissions(tasks,arms):
    items = {}
    for name in old.PUBLIC:
        for k in MODELS:
            for case,row in zip(tasks[name],arms[k][name],strict=True):
                if case["suite"] in grades.nano19.CODE:
                    token = grades.nano19.sandbox_key(name,k,case,row)
                    items[token] = name,case,row["answer"]
    if len(items)!=46*len(MODELS):
        raise ValueError("Missing or duplicated code submission")
    return items


def compare(cases,rows,paired=False):
    if not cases or any([r["id"] for r in arm]!=[c["id"] for c in cases] for arm in rows.values()):
        raise ValueError("Unmatched comparison")
    result = dict(total=len(cases),counts={k:sum(r["passed"] for r in rows[k]) for k in MODELS})
    if paired:
        if (len({c["pair"] for c in cases})*2!=len(cases)
                or any(a["pair"]!=b["pair"] for a,b in zip(cases[::2],cases[1::2],strict=True))):
            raise ValueError("Incorrect passage pairing")
        pairs = {k:grades.nano19.paired_cases(rows[k]) for k in MODELS}
        for group in pairs.values():
            for row,c in zip(group,cases[::2],strict=True):
                row["id"]=c["pair"]
        result.update(pairs=len(cases)//2,complete={k:sum(r["passed"] for r in v) for k,v in pairs.items()})
    for label,(left,right) in COMPARISONS.items():
        delta = grades._change(rows[left],rows[right],cluster=paired,track=left!=QWEN)
        if paired:
            delta["paired"]=grades._change(pairs[left],pairs[right],track=left!=QWEN)
        result[label]=delta
    return result


def score(tasks,arms,votes):
    if set(votes)!=set(submissions(tasks,arms)) or any(type(v) is not bool for v in votes.values()):
        raise ValueError("Incomplete execution verdicts")
    remaining = votes.copy()
    groups = {}
    for name,cases in tasks.items():
        grader = grades.nano23_grades.score if name in old.PUBLIC else grades.nano24_grades.fresh_score
        results = {}
        for k in MODELS:
            arm = grader(name,cases,k,arms[k][name],remaining)
            grades.gate.recount(cases,arm,regrade=False)
            results[k]=arm["cases"]
        for answers in zip(*results.values(),strict=True):
            seen = {}
            for r in answers:
                if seen.setdefault(r["answer"],r["passed"])!=r["passed"]:
                    raise ValueError("Conflicting verdicts")
        groups[name]=results
    if remaining:
        raise ValueError("Unused execution verdicts")

    def subset(names,paired=False,**filters):
        selected = [(name,i,c) for name in names for i,c in enumerate(tasks[name])
                    if all(c[k]==v for k,v in filters.items())]
        return compare([c for _,_,c in selected],
                       {k:[groups[name][k][i] for name,i,_ in selected] for k in MODELS},paired)

    scores = dict(public=subset(old.PUBLIC),categories={k:subset(old.PUBLIC,suite=k) for k in public.SUITES})
    for name in controls.SAMPLES:
        group = subset([name],True)
        group["tasks"] = {k:subset([name],k=="language",task=k) for k in sorted({c["task"] for c in tasks[name]})}
        group["mixed"] = subset([name],True,section="mixed")
        scores[name]=group
    return scores


def decision(scores,logs,raw):
    result = {"promote":False}
    for label in ("raw","integrated"):
        checks = {k:scores[k][label]["losses"]==0 for k in ("public",*controls.SAMPLES)}
        for k in controls.SAMPLES:
            checks[k+"_calculation"]=scores[k]["tasks"]["calculation"][label]["delta_pp"]>0
        if label=="raw":
            checks["historical"]=raw["total"]==2176 and not raw["losses"]
            checks["text"]=raw["prose"]["after"]<raw["prose"]["before"]
        else:
            checks["historical"]=(sum(r["total"] for r in logs.values())==7049
                                  and not any(r["losses"] or r["pending"] for r in logs.values()))
        result[label]=dict(checks=checks,passed=all(checks.values()))
    return result


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    first = digest(collect.PINS)
    expected = {} if grade else json.loads(REPORT.read_text())
    if not grade and expected["first"]!=first:
        raise ValueError("First record changed")
    tasks,candidate,packet,attempts,run = collect.read()
    print("Reconstructing sealed controls",flush=True)
    prior,reference,earlier,recorded = retention.reference()
    if any(prior[k]!=tasks[k] for k in old.PUBLIC) or earlier!=packet:
        raise ValueError("Earlier comparisons changed")
    model = runtime.Decoder(None,json.loads(runtime.PARAMS.read_text()))
    arms,coverage = assemble(tasks,candidate,reference,model)
    logs = retention.replay(model,packet,attempts,recorded)
    raw = retention.raw(run)
    items = submissions(tasks,arms)
    if grade and not VERDICTS.exists():
        print("Checking",len(items),"code submissions",flush=True)
        save(VERDICTS,dict(first=first,**execution.verdicts(items)))
    sha = digest(VERDICTS) if grade else expected["verdicts"]
    cache = json.loads(public_worker.verified(VERDICTS,sha))
    if cache["first"]!=first:
        raise ValueError("Stale code verdicts")
    scores = score(tasks,arms,cache["answers"])
    previous = json.loads(baseline.REPORT.read_text())["scores"]
    for k,older in ((BASE,prev.worker.KEY),(OLD,prev.worker.RAW),(QWEN,QWEN)):
        if (scores["public"]["counts"][k]!=previous["public"]["counts"][older]
                or any(s["counts"][k]!=previous["categories"][name]["counts"][older]
                       for name,s in scores["categories"].items())):
            raise ValueError("Changed public reference")
    if first!=digest(collect.PINS):
        raise ValueError("Changed first responses")
    files = collect.prepare.prior.old.files([Path(__file__),Path(retention.__file__),Path(execution.__file__),
        Path(grades.__file__),Path(retention.parent.__file__),Path(controls.check.__file__),baseline.REPORT])
    result = dict(first=first,files=files,verdicts=sha,submissions=len(items),distinct=cache["distinct"],
                  scores=scores,coverage=coverage,history=logs,raw=raw,decision=decision(scores,logs,raw))
    if grade:
        save(REPORT,result)
    if json.loads(REPORT.read_text())!=result:
        raise ValueError("Different recount")
    for name in ("public",*controls.SAMPLES):
        print(name,scores[name]["counts"])
    print(result["decision"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grade",action="store_true",help="grade sealed submissions once")
    assess(parser.parse_args().grade)
