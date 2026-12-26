"""Matched first-answer comparison. Only --grade runs the sandboxed code tests."""
import argparse
from collections import Counter
import json
from pathlib import Path

from evals import holdout18_code,nano11_gate,nano13_retention,nano18 as trial,nano18_guard as prior
from evals import nano18_guard_collect as capture,nano18_collect as old,nano18_controls as historical
from evals import nano19_collect as collect,nano19_controls as controls,nano19_worker as worker
from evals import public,public_transfer,public_worker,unseen19
from evals.nano12_controls import save
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest

HERE = Path(__file__).parent
GRADES = controls.FOLDER/"code-grades.json"
CODE_PIN = HERE/"nano19_sandbox.json"
RESULTS = HERE/"nano19_results.json"
ARMS = (controls.OLD,worker.KEY,controls.QWEN,controls.BASE,worker.BASE)
CODE = (*trial.CODE,"implementation")


def unpack(key,rows):
    return dict(model=key,cases=[dict(id=row["id"],prompt_tokens=row["prompt_tokens"],**row[key])
                                 for row in rows])


def new_inputs(name,cases,pin):
    rows = collect.read(name,cases,pin)
    arms = [unpack(key,rows) for key in (worker.KEY,worker.BASE)]
    if name=="unseen":
        arms+=controls.read(cases,json.loads(controls.PINS.read_text()))
    return arms


def sandbox_key(name,key,case,row):
    if case["id"]!=row["id"]:
        raise ValueError("Code input mismatch")
    return public.digest([name,key,row["id"],row["answer"]])


def grade_code(pin):
    if GRADES.exists() or RESULTS.exists() or CODE_PIN.exists():
        raise FileExistsError("Code already graded")
    verdicts = {}
    for name,cases in collect.packets():
        if name=="retention":
            continue
        for arm in new_inputs(name,cases,pin):
            for case,row in zip(cases,arm["cases"],strict=True):
                if case["suite"] in CODE:
                    key = sandbox_key(name,arm["model"],case,row)
                    grader = (unseen19 if name=="unseen" else holdout18_code if name=="code"
                              else public.SUITES[case["suite"]])
                    if key in verdicts:
                        raise ValueError("Repeated submission")
                    verdicts[key] = grader.grade(case,row["answer"])
    if len(verdicts)!=172 or any(type(v) is not bool for v in verdicts.values()):
        raise ValueError("Incomplete sandbox run")
    save(GRADES,verdicts)
    save(CODE_PIN,{"sha256":digest(GRADES)})


def score(name,cases,arm,grades):
    if name!="unseen":
        return trial.score(name,cases,arm,grades)
    counts = Counter()
    for case,row in zip(cases,arm["cases"],strict=True):
        suite = case["suite"]
        if suite in CODE:
            ok = grades.pop(sandbox_key(name,arm["model"],case,row))
        else:
            ok = unseen19.grade(case,row["answer"])
        counts[suite]+=ok
        row.update(suite=suite,passed=ok,prompt_sha256=public.digest(case["prompt"]))
    arm.update(scores=dict(counts),passed=sum(counts.values()))
    nano11_gate.recount(cases,arm,regrade=False)


def earlier(name,cases,replay,grades,trial_pin):
    models = trial.previous(name,cases) if name=="expanded" else historical.read(name,cases)
    old_parent = models[-1]
    qwen = next(m for m in models if m["model"]==controls.QWEN)
    lm,integrated = old.read(name,cases,trial_pin)
    if name!="expanded":
        for arm in (old_parent,qwen):
            trial.score(name,cases,arm,grades)
    for arm in (lm,integrated):
        trial.score(name,cases,arm,grades)
    rows = []
    for c,guard,original,parent in zip(cases,replay,integrated["cases"],old_parent["cases"],strict=True):
        source = parent if prior.check_route(c,guard,original) else original
        prior.check_answer(guard,source)
        rows.append(dict(source,route=guard["route"]))
    scores = Counter()
    for r in rows:
        scores[r["suite"]]+=r["passed"]
    baseline = dict(model=controls.OLD,cases=rows,scores=dict(scores),passed=sum(scores.values()))
    for arm in (baseline,lm,qwen):
        nano11_gate.recount(cases,arm,regrade=False)
    return [baseline,lm,qwen]



def paired_cases(rows):
    return [dict(id=a["id"],suite=a["suite"],passed=a["passed"] and b["passed"])
            for a,b in zip(rows[::2],rows[1::2],strict=True)]


def summarize(name,cases,arms):
    by_key = {arm["model"]:arm for arm in arms}
    if (len(arms)!=len(ARMS) or set(by_key)!=set(ARMS)
            or any([c["id"] for c in cases]!=[r["id"] for r in arm["cases"]] for arm in arms)):
        raise ValueError("Missing or duplicate model")
    before,after,_,base,updated = (by_key[k]["cases"] for k in ARMS)
    routes = Counter()
    contributions = Counter()
    for c,prev,new in zip(cases,before,after,strict=True):
        route = new["route"]
        if (prev["prompt_tokens"]!=new["prompt_tokens"] or
                route=="fallback" and any(prev[k]!=new[k] for k in trial.COMPLETION)):
            raise ValueError("Invalid fallback or different prompt")
        routes[route]+=1
        contributions[route]+=new["passed"]
    for subset in zip(*(arm["cases"] for arm in arms),strict=True):
        verdicts = {}
        for row in subset:
            if verdicts.setdefault(row["answer"],row["passed"])!=row["passed"]:
                raise ValueError("Inconsistent grade for identical answers")
    result = dict(total=len(cases),counts={k:by_key[k]["passed"] for k in ARMS},
                  suites={k:by_key[k]["scores"] for k in ARMS},routes=dict(routes),
                  correct_by_route=dict(contributions),integrated=nano11_gate.paired(before,after),
                  language=nano11_gate.paired(base,updated))
    if name=="unseen":
        result["pairs"] = {k:sum(a["passed"] for a in paired_cases(by_key[k]["cases"])) for k in ARMS}
        result["pair_delta"] = nano11_gate.paired(paired_cases(before),paired_cases(after))
        result["language_pair_delta"] = nano11_gate.paired(paired_cases(base),paired_cases(updated))
        # Answers in each contrast pair are dependent. Use only the pair as the test unit.
        for k in ("integrated","language"):
            del result[k]["p"]
    return result


def historical_answers(cases,guards,pin):
    frozen = old.read("history",cases,pin)[0]["cases"]
    parents = [r for name,source in old.HISTORY.items() for r in trial.previous(name,source())[-1]["cases"]]
    for c,row,original,parent in zip(cases,guards,frozen,parents,strict=True):
        veto = prior.check_route(c,row,original)
        trial.match(original,parent,cached=True)
        yield parent if veto else original


def retention(cases,rows,data,base,pin,expanded):
    fresh,history,familiar = cases[:24],cases[24:-1792],cases[-1792:]
    if (len(history)!=2176 or len(rows)!=3992 or len(data["fresh"])!=24 or
            len(data["retention"])!=3968):
        raise ValueError("Incomplete retention packet")
    def compare(group,outputs,answers):
        before,after = [],[]
        changed = 0
        for c,r,a in zip(group,outputs,answers,strict=True):
            new = a
            if worker.KEY in r:
                if any(r["previous"][k]!=a[k] for k in trial.COMPLETION):
                    raise ValueError("Regenerated 1.8 answer differs from pinned baseline")
                new = r[worker.KEY]
                changed+=1
            for collection,out in ((before,a),(after,new)):
                collection.append(dict(id=c["id"],suite=c["suite"],passed=public_transfer.grade(c,out["answer"])))
        changes = nano11_gate.paired(before,after)
        # History also contains paired and related prompts. Keep descriptive counts only.
        del changes["p"]
        return dict(total=len(group),rerun=changed,before=sum(r["passed"] for r in before),
                    after=sum(r["passed"] for r in after),**changes)
    reading = compare(fresh,rows[:24],(r["guarded"] for r in data["fresh"]))
    answers = historical_answers(history,data["retention"][:2176],pin)
    past = compare(history,rows[24:-1792],answers)
    if (reading["before"]!=base["fresh"]["counts"][controls.OLD]["passed"]
            or past["before"]+expanded["counts"][controls.OLD]!=base["history"]["passed"]):
        raise ValueError("Changed earlier results")
    fam = Counter(total=1792,rerun=0,wins=0,losses=0)
    for c,r,(_,q,a) in zip(familiar,rows[-1792:],nano13_retention.turns(Tokenizer()),strict=True):
        if q!=c["prompt"]:
            raise ValueError("Wrong familiar prompt")
        if worker.KEY in r:
            prev,new = (r[k]["answer"]==a and r[k]["finish_reason"]=="stop" for k in ("previous",worker.KEY))
            fam.update(rerun=1,wins=new and not prev,losses=prev and not new)
    return dict(reading=reading,history_excluding_expanded=past,familiar=dict(fam))



def assessment(pin):
    base = prior.assessment()
    if json.loads(prior.RESULTS.read_text())!=base:
        raise ValueError("Changed 1.8 baseline")
    inputs = capture.prompts()
    hashes = json.loads(capture.PINS.read_text())
    identity = capture.worker.identity()
    data = {m:capture.read(m,inputs[m],hashes,identity) for m in capture.MODES}
    old_grades = json.loads(public_worker.verified(trial.GRADES,json.loads(trial.RESULTS.read_text())["files"][trial.GRADES.name]))
    trial_pin = trial.worker.checked()
    grades = json.loads(public_worker.verified(GRADES,json.loads(CODE_PIN.read_text())["sha256"]))
    files = [worker.runtime.PIN,Path(__file__),collect.PINS,controls.PINS,GRADES,CODE_PIN,prior.RESULTS,
             Path(collect.__file__),Path(unseen19.__file__),Path(controls.__file__),Path(trial.__file__)]
    result = dict(files={p.name:digest(p) for p in files})
    offset = 0
    for name,cases in collect.packets():
        if name=="retention":
            rows = collect.read(name,cases,pin)
            result[name] = retention(cases,rows,data,base,trial_pin,result["expanded"])
            continue
        arms = new_inputs(name,cases,pin)
        for arm in arms:
            score(name,cases,arm,grades)
        if name!="unseen":
            replay = data["public"][offset:offset+len(cases)]
            arms+=earlier(name,cases,replay,old_grades,trial_pin)
            offset+=len(cases)
        result[name] = summarize(name,cases,arms)
        if name!="unseen" and result[name]["counts"][controls.OLD]!=base[name]["passed"]:
            raise ValueError("Wrong public baseline")
    if grades or offset!=len(data["public"]) or offset!=143 or worker.checked()!=pin:
        raise ValueError("Incomplete evaluation or changed model")
    result["integrated_losses"] = sum(result[name]["integrated"]["losses"] for name in old.PUBLIC)
    result["integrated_losses"]+=sum(r["losses"] for r in result["retention"].values())
    new = result["unseen"]
    result["net_transfer_gain"] = all(new[k]["wins"]>new[k]["losses"] for k in ("pair_delta","integrated"))
    return result


def public_table(record):
    """Always show the same three public samples and the same comparison arms."""
    lines = ["| Public sample | Nano 1.8-guarded | Nano 1.9 | Raw Qwen3.5-4B (4-bit) |",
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
