"""Grade pinned first responses once, then recount without executing generated code."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path

from evals import holdout18,holdout18_code,nano11_gate,nano13_retention
from evals import nano17_bridge as prior,nano17_public,nano18_collect as collect,nano18_controls as controls
from evals import nano18_worker as worker,public,public_transfer,public_worker
from evals.nano12_controls import protocol,save
from model.nano import __main__ as nano
from model.nano11.sources import digest

HERE = Path(__file__).parent
FAMILIAR = HERE/"nano18_familiar.json"
RESULTS = HERE/"nano18_results.json"
GRADES = collect.FOLDER/"code-grades.json"
CODE_PIN = HERE/"nano18_sandbox.json"
COMPLETION = ("answer","finish_reason","generation_tokens")
CODE = ("humanevalplus","mbppplus","polyglot")


def previous(name,cases):
    pins = json.loads(prior.RESULTS.read_text())
    record = json.loads(public_worker.verified(prior.output(name),pins[name]))
    if record["suite"]!=name or any(record[k]!=v for k,v in protocol(cases).items()):
        raise ValueError("Different baseline packet")
    by_key = {arm["model"]:arm for arm in record["models"]}
    arms = [by_key[k] for k in controls.CONTROLS]
    if arms[-1]["provenance"]!=prior.worker.checked():
        raise ValueError("Wrong parent")
    for arm in arms:
        nano11_gate.recount(cases,arm,regrade=name!="expanded")
    return arms


def grade_code(pin):
    # The only path executing submissions. Never run on audit or from user files.
    if GRADES.exists() or RESULTS.exists() or CODE_PIN.exists():
        raise FileExistsError("Code grading already recorded")
    grades = {}
    for name in ("code","expanded"):
        rows = collect.PUBLIC[name]()
        arms = collect.read(name,rows,pin)
        if name=="code":
            arms = controls.read(name,rows)+arms
        for arm in arms:
            print("Sandbox grading",name,arm["model"],flush=True)
            for case,row in zip(rows,arm["cases"],strict=True):
                if case["suite"] in CODE:
                    grader = holdout18_code if name=="code" else public.SUITES[case["suite"]]
                    key = public.digest([name,arm["model"],case["id"],row["answer"]])
                    if key in grades or case["id"]!=row["id"]:
                        raise ValueError("Duplicate or misaligned submission")
                    grades[key] = grader.grade(case,row["answer"])
    if len(grades)!=172 or any(type(v) is not bool for v in grades.values()):
        raise ValueError("Incomplete code grading")
    save(GRADES,grades)
    save(CODE_PIN,{"sha256":digest(GRADES)})


def score(name,cases,arm,grades):
    scores = dict.fromkeys((c["suite"] for c in cases),0)
    for case,row in zip(cases,arm["cases"],strict=True):
        suite = case["suite"]
        answer = row["answer"]
        if case["id"]!=row["id"] or not isinstance(answer,str):
            raise ValueError("Unmatched answer")
        if name=="history":
            passed = public_transfer.grade(case,answer)
        elif suite in CODE:
            passed = grades.pop(public.digest([name,arm["model"],case["id"],answer]))
        else:
            grader = holdout18 if name=="holdout" else public.SUITES[suite]
            passed = grader.grade(case,answer)
        row.update(passed=passed,suite=suite,prompt_sha256=public.digest(case["prompt"]))
        scores[suite]+=passed
    arm.update(passed=sum(scores.values()),scores=scores)
    nano11_gate.recount(cases,arm,regrade=False)


def match(row,before,*,cached):
    if row["id"]!=before["id"] or row["prompt_tokens"]!=before["prompt_tokens"]:
        raise ValueError("Different prompt or tokenizer")
    if row["route"]=="parent":
        if cached:
            if any(k in row for k in COMPLETION):
                raise ValueError("Deferral overwrites an existing completion")
            row.update({k:before[k] for k in COMPLETION})
        elif any(row[k]!=before[k] for k in COMPLETION):
            raise ValueError("Live fallback disagrees with frozen parent")


def history(rows,arm):
    offset = 0
    totals = Counter()
    for name,source in collect.HISTORY.items():
        cases = source()
        if cases!=rows[offset:offset+len(cases)]:
            raise ValueError("Historical packets changed")
        old = previous(name,cases)[-1]
        new = dict(cases=arm["cases"][offset:offset+len(cases)])
        for row,before in zip(new["cases"],old["cases"],strict=True):
            match(row,before,cached=True)
        score("history",cases,new,{})
        changes = nano11_gate.paired(old["cases"],new["cases"])
        totals.update(total=len(cases),before=old["passed"],after=new["passed"],
                      affected=sum(r["route"]!="parent" for r in new["cases"]),
                      wins=changes["wins"],losses=changes["losses"])
        offset+=len(cases)
    if offset!=len(rows):
        raise ValueError("Extra historical rows")
    return totals


def validate_counts(row):
    if (set(row) not in ({"total"},{"total","affected","changed","wins","losses"})
            or any(type(v) is not int or v<0 for v in row.values())
            or not row.get("wins",0)+row.get("losses",0)<=row.get("changed",0)<=row.get("affected",0)<=row["total"]):
        raise ValueError("Invalid retention record")


def familiar(pin):
    data = json.loads(FAMILIAR.read_text())
    turns = list(nano13_retention.turns(nano.Tokenizer()))
    counts = data["counts"]
    for row in counts.values():
        validate_counts(row)
    if (data["weights"]!=pin["package"]["weights"] or data["packet"]!=public.digest(turns)
            or len(turns)!=1792 or Counter(k for k,_,_ in turns)!={k:v["total"] for k,v in counts.items()}):
        raise ValueError("Incomplete familiar coverage")
    return {k:sum(v.get(k,0) for v in counts.values()) for k in ("total","affected","wins","losses")}


def diagnostics(name,cases,models):
    # Use the existing parser and first-answer failure taxonomy. No generation,
    # cleanup, execution or credit for a correct interface alone.
    interfaces = {}
    if name=="expanded":
        interfaces = nano17_public._interfaces()
    elif name=="code":
        for suite in holdout18_code.SUITES:
            for key,row in holdout18_code._select(suite).items():
                arities = {len(args) for args in row["base_input"]+row["plus_input"]}
                interfaces[key] = {row["entry_point"]:(ast.FunctionDef,arities)}
    tok = nano.Tokenizer()
    lengths = [len(nano.prompt_ids(tok,r["prompt"],384)) for r in cases]
    grades = {}
    result = {}
    for arm in models:
        info = nano17_public._summary(cases,arm,lengths,interfaces,grades)
        if arm["model"] in worker.KEYS:
            result[arm["model"]] = {k:v["failures"] for k,v in info["suites"].items() if v["failures"]}
    return result


def detail(name,cases,models):
    old,raw,integrated = models[-3:]
    for row,before,lm in zip(integrated["cases"],old["cases"],raw["cases"],strict=True):
        match(row,before,cached=False)
        if row["route"]=="language" and any(row[k]!=lm[k] for k in COMPLETION):
            raise ValueError("Integrated generator disagrees with raw")
    routes = {}
    for row,before in zip(integrated["cases"],old["cases"],strict=True):
        group = routes.setdefault(row["route"],Counter())
        group.update(total=1,correct=row["passed"],wins=row["passed"] and not before["passed"],
                     losses=before["passed"] and not row["passed"])
    results = {m["model"]:dict(passed=m["passed"],scores=m["scores"],
               empty=sum(not r["answer"].strip() for r in m["cases"]),
               capped=sum(r["finish_reason"]=="length" for r in m["cases"])) for m in models}
    return dict(total=len(cases),sizes=Counter(c["suite"] for c in cases),models=results,routes=routes,
                failures=diagnostics(name,cases,models),
                generator=nano11_gate.paired(models[-4]["cases"],raw["cases"]),
                paired=nano11_gate.paired(old["cases"],integrated["cases"]))


def passes(result,minimum):
    pair = result["paired"]
    return (pair["wins"]-pair["losses"]>=minimum and pair["improved_categories"]>=2
            and pair["p"]<.05)


def assessment(pin,grades):
    result = {"familiar":familiar(pin)}
    for name,cases in collect.packets():
        arms = collect.read(name,cases,pin)
        if name=="history":
            old = history(cases,arms[0])
            continue
        if name=="expanded":
            models = previous(name,cases)
        else:
            models = controls.read(name,cases)
            for arm in models:
                score(name,cases,arm,grades)
        for arm in arms:
            score(name,cases,arm,grades)
        result[name] = detail(name,cases,models+arms)
    if grades:
        raise ValueError("Unused code grades")
    expanded = result["expanded"]
    pair = expanded["paired"]
    old.update(total=expanded["total"],wins=pair["wins"],losses=pair["losses"],
               before=expanded["models"][controls.CONTROLS[-1]]["passed"],
               after=expanded["models"][worker.KEYS[-1]]["passed"],
               affected=expanded["total"]-expanded["routes"].get("parent",{}).get("total",0))
    if ([result[k]["total"] for k in collect.PUBLIC]!=[57,16,70] or old["total"]!=2246
            or old["after"]-old["before"]!=old["wins"]-old["losses"]):
        raise ValueError("Incomplete or inconsistent evaluation")
    result["history"] = old
    result["gates"] = dict(transfer=passes(result["holdout"],.1*result["holdout"]["total"]),
                            expanded=passes(expanded,10),
                            retention=old["losses"]==result["familiar"]["losses"]==0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume",action="store_true",help="finish a pinned sandbox run without re-execution")
    group.add_argument("--grade",action="store_true",help="run pinned submissions in isolated sandboxes once")
    args = parser.parse_args()
    pin = worker.checked()
    if args.grade:
        grade_code(pin)
    recorded = json.loads(RESULTS.read_text()) if RESULTS.exists() else None
    if args.resume and recorded is not None:
        raise ValueError("Results already recorded. Run without options to audit.")
    if recorded is None and not (args.grade or args.resume):
        raise ValueError("Missing pinned results")
    paths = [GRADES,CODE_PIN,FAMILIAR,collect.FIRST,controls.PINS,prior.RESULTS,worker.runtime.PIN,
             holdout18.PACKET,holdout18_code.PACKET]
    sources = {p.name:digest(p) for p in paths}
    if recorded and recorded["files"]!=sources:
        raise ValueError("Changed evidence")
    grades = json.loads(public_worker.verified(GRADES,json.loads(CODE_PIN.read_text())["sha256"]))
    if len(grades)!=172 or any(type(v) is not bool for v in grades.values()):
        raise ValueError("Invalid code grade record")
    summary = assessment(pin,grades)
    if worker.checked()!=pin:
        raise ValueError("Changed model")
    record = dict(files=sources,summary=summary)
    if args.grade or args.resume:
        save(RESULTS,record)
    elif record!=recorded:
        raise ValueError("Recount differs from pinned results")
    print(json.dumps(summary,indent=2,sort_keys=True))


if __name__=="__main__":
    main()
