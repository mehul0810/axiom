"""Audit first answers on unchanged public samples, transfer and previous successes."""
import argparse
from collections import Counter
import json
from pathlib import Path

from evals import holdout18_code,nano11_gate,nano13_retention,nano18 as trial
from evals import nano18_controls as historical,nano18_guard_collect as capture
from evals import nano19 as prior,nano19_collect as previous,nano19_worker as parent
from evals import nano20_collect as collect,nano20_controls as controls,nano20_worker as worker
from evals import public,public_transfer,public_worker,unseen19,unseen20
from evals.nano12_controls import save
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest

HERE = Path(__file__).parent
GRADES = controls.FOLDER/"code-grades.json"
CODE_PIN = HERE/"nano20_sandbox.json"
RESULTS = HERE/"nano20_results.json"
ARMS = (parent.KEY,worker.KEY,controls.QWEN,parent.BASE,worker.BASE)
PAIRED = {"unseen":unseen19,"fresh":unseen20}


def inputs(name,cases,pin):
    data = collect.read(name,cases,pin)
    arms = [prior.unpack(k,data) for k in (worker.KEY,worker.BASE)]
    if name=="fresh":
        arms.extend(controls.read(cases,json.loads(controls.PINS.read_text())))
    return arms


def grade_code(pin):
    if any(p.exists() for p in (GRADES,CODE_PIN,RESULTS)):
        raise FileExistsError("Sandbox results already exist")
    grades = {}
    for name,cases in collect.packets():
        if name=="retention":
            continue
        for arm in inputs(name,cases,pin):
            for c,r in zip(cases,arm["cases"],strict=True):
                if c["suite"] not in prior.CODE:
                    continue
                key = prior.sandbox_key(name,arm["model"],c,r)
                if key in grades:
                    raise ValueError("Repeated submission")
                grader = (PAIRED[name] if name in PAIRED else holdout18_code if name=="code"
                          else public.SUITES[c["suite"]])
                grades[key] = grader.grade(c,r["answer"])
    # 2 new arms on 46 public and 16 earlier coding tasks, 5 arms on 20 fresh.
    if len(grades)!=224 or not all(type(v) is bool for v in grades.values()):
        raise ValueError("Incomplete code checks")
    save(GRADES,grades)
    save(CODE_PIN,dict(sha256=digest(GRADES)))


def earlier(name,cases,grades,older):
    if name=="unseen":
        models = prior.new_inputs(name,cases,parent.checked())
        arms = [a for a in models if a["model"] in ARMS]
        for arm in arms:
            prior.score(name,cases,arm,grades)
        return arms
    rows = previous.read(name,cases,parent.checked())
    arms = [prior.unpack(k,rows) for k in (parent.KEY,parent.BASE)]
    for arm in arms:
        prior.score(name,cases,arm,grades)
    models = trial.previous(name,cases) if name=="expanded" else historical.read(name,cases)
    qwen = next(a for a in models if a["model"]==controls.QWEN)
    if name!="expanded":
        trial.score(name,cases,qwen,older)
    return [*arms,qwen]


def check_answer(a,b):
    if any(a[k]!=b[k] for k in trial.COMPLETION):
        raise ValueError("Changed answer on an identical path")


def summarize(name,cases,arms):
    by_key = {arm["model"]:arm for arm in arms}
    if len(arms)!=len(ARMS) or set(by_key)!=set(ARMS):
        raise ValueError("Incomplete comparison")
    for arm in arms:
        nano11_gate.recount(cases,arm,regrade=False)
    prev,after,_,base,updated = (by_key[k]["cases"] for k in ARMS)
    usage,passed = Counter(),Counter()
    for a,b,qwen,x,y in zip(*(by_key[k]["cases"] for k in ARMS),strict=True):
        if len({r["prompt_tokens"] for r in (a,b,x,y)})!=1:
            raise ValueError("Different Nano prompt lengths")
        if b["route"]=="fallback":
            check_answer(b,a)
        verdicts = {}
        for r in (a,b,qwen,x,y):
            if verdicts.setdefault(r["answer"],r["passed"])!=r["passed"]:
                raise ValueError("Inconsistent verdicts on identical answers")
        usage[b["route"]]+=1
        passed[b["route"]]+=b["passed"]
    result = dict(total=len(cases),counts={k:by_key[k]["passed"] for k in ARMS},
                  suites={k:by_key[k]["scores"] for k in ARMS},routes=dict(usage),
                  correct_by_route=dict(passed),integrated=nano11_gate.paired(prev,after),
                  language=nano11_gate.paired(base,updated))
    if name in PAIRED:
        pairs = {k:prior.paired_cases(by_key[k]["cases"]) for k in ARMS}
        result["pairs"] = {k:sum(r["passed"] for r in p) for k,p in pairs.items()}
        result["pair_delta"] = nano11_gate.paired(pairs[parent.KEY],pairs[worker.KEY])
        result["language_pair_delta"] = nano11_gate.paired(pairs[parent.BASE],pairs[worker.BASE])
        # Only the whole pair is a statistical unit.
        for k in ("integrated","language"):
            del result[k]["p"]
    return result


def historical_baselines(cases):
    packets = capture.prompts()
    hashes = json.loads(capture.PINS.read_text())
    identity = capture.worker.identity()
    reading = capture.read("fresh",packets["fresh"],hashes,identity)
    history = capture.read("retention",packets["retention"],hashes,identity)
    frozen = [r["guarded"] for r in reading]
    frozen.extend(prior.historical_answers(cases[24:-1792],history[:-1792],trial.worker.checked()))
    records = previous.read("retention",cases,parent.checked())
    for baseline,r in zip(frozen,records[:-1792],strict=True):
        if parent.KEY in r:
            check_answer(baseline,r["previous"])
            yield r[parent.KEY]
        else:
            yield baseline


def retention(cases,rows,baseline):
    if len(cases)!=3992 or len(rows)!=3992:
        raise ValueError("Incomplete regression set")
    metrics = {k:dict(total=0,rerun=0,wins=0,losses=0,before=0,after=0)
               for k in ("reading","history_excluding_expanded","familiar")}
    def count(key,rerun,ok,now):
        result = metrics[key]
        result["total"]+=1
        result["rerun"]+=rerun
        result["wins"]+=now and not ok
        result["losses"]+=ok and not now
        result["before"]+=ok
        result["after"]+=now
    for i,(c,row,a) in enumerate(zip(cases[:-1792],rows[:-1792],historical_baselines(cases),strict=True)):
        if worker.KEY in row:
            check_answer(a,row["previous"])
        b = row.get(worker.KEY,a)
        count("reading" if i<24 else "history_excluding_expanded",worker.KEY in row,
              public_transfer.grade(c,a["answer"]),public_transfer.grade(c,b["answer"]))
    # Familiar successes are known only on rerun cases, so do not invent a total.
    for c,r,(_,q,expected) in zip(cases[-1792:],rows[-1792:],nano13_retention.turns(Tokenizer()),strict=True):
        if q!=c["prompt"]:
            raise ValueError("Changed familiar prompt")
        rerun = worker.KEY in r
        ok,now = (rerun and r[k]["answer"]==expected and r[k]["finish_reason"]=="stop"
                  for k in ("previous",worker.KEY))
        count("familiar",rerun,ok,now)
    for field in ("before","after"):
        del metrics["familiar"][field]
    for k in ("reading","history_excluding_expanded"):
        if metrics[k]["before"]!=baseline["retention"][k]["after"]:
            raise ValueError("Historical success count changed")
    return metrics


def baselines():
    baseline = json.loads(prior.RESULTS.read_text())
    if prior.assessment(parent.checked())!=baseline:
        raise ValueError("Different Nano 1.9 results")
    grades = json.loads(public_worker.verified(prior.GRADES,baseline["files"][prior.GRADES.name]))
    older = json.loads(public_worker.verified(trial.GRADES,json.loads(trial.RESULTS.read_text())["files"][trial.GRADES.name]))
    return baseline,grades,older


def assessment(pin):
    baseline,grades19,grades18 = baselines()
    grades = json.loads(public_worker.verified(GRADES,json.loads(CODE_PIN.read_text())["sha256"]))
    files = (worker.runtime.PIN,Path(__file__),collect.PINS,controls.PINS,GRADES,CODE_PIN,prior.RESULTS,
             Path(collect.__file__),Path(unseen20.__file__),Path(controls.__file__),HERE/"nano20_language.json")
    result = dict(files={p.name:digest(p) for p in files})
    for name,cases in collect.packets():
        if name=="retention":
            result[name] = retention(cases,collect.read(name,cases,pin),baseline)
            continue
        arms = inputs(name,cases,pin)
        for arm in arms:
            # Both contrast packets use the same exact-text contract. Code
            # grades were already bound to the packet, model, id and answer.
            if name in PAIRED:
                for c,r in zip(cases,arm["cases"],strict=True):
                    if c["suite"]=="implementation":
                        r["passed"] = grades.pop(prior.sandbox_key(name,arm["model"],c,r))
                    else:
                        r["passed"] = PAIRED[name].grade(c,r["answer"])
                    r.update(suite=c["suite"],prompt_sha256=public.digest(c["prompt"]))
                counter = Counter()
                for row in arm["cases"]:
                    counter[row["suite"]]+=row["passed"]
                arm.update(scores=dict(counter),passed=sum(counter.values()))
            else:
                trial.score(name,cases,arm,grades)
        if name!="fresh":
            arms.extend(earlier(name,cases,grades19,grades18))
        result[name] = summarize(name,cases,arms)
        if name!="fresh" and any(result[name]["suites"][k]!=baseline[name]["suites"][k]
                                 for k in (parent.KEY,parent.BASE,controls.QWEN)):
            raise ValueError("Incorrect comparison model")
    if grades or worker.checked()!=pin:
        raise ValueError("Unused grades or changed candidate")
    groups = [result[k]["integrated"] for k in (*previous.old.PUBLIC,"unseen")]
    groups.extend(result["retention"].values())
    total = sum(result[k]["total"] for k in (*previous.old.PUBLIC,"unseen"))
    total+=sum(g["total"] for g in result["retention"].values())
    if total!=4183 or result["fresh"]["total"]!=60:
        raise ValueError("Incomplete retention or transfer comparison")
    result["retention_totals"] = dict(total=total,wins=sum(g["wins"] for g in groups),
                                     losses=sum(g["losses"] for g in groups))
    fresh = result["fresh"]
    result["net_transfer_gain"] = all(fresh[k]["wins"]>fresh[k]["losses"] for k in ("pair_delta","integrated"))
    return result


def public_table(record):
    lines = ["| Public sample | Nano 1.9 | Nano 2.0 | Raw Qwen3.5-4B (4-bit) |",
             "|---|---:|---:|---:|"]
    for name,title in (("holdout","Four suites"),("code","Additional Python"),
                       ("expanded","Original seven suites")):
        group = record[name]
        cells = [f'{group["counts"][key]}/{group["total"]}' for key in ARMS[:3]]
        lines.append("| "+" | ".join([title,*cells])+" |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--grade",action="store_true")
    mode.add_argument("--resume",action="store_true")
    parser.add_argument("--public",action="store_true",help="show the public comparison only")
    args = parser.parse_args()
    pin = worker.checked()
    if args.grade:
        grade_code(pin)
    if not (args.grade or args.resume or RESULTS.exists()):
        raise ValueError("No completed audit to verify")
    record = assessment(pin)
    if not RESULTS.exists():
        save(RESULTS,record)
    if json.loads(RESULTS.read_text())!=record:
        raise ValueError("Changed result")
    print(public_table(record) if args.public else json.dumps(record,indent=2))


if __name__=="__main__":
    main()
