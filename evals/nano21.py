"""Audit first answers on unchanged public samples, transfer and previous successes."""
import argparse
from collections import Counter
import json
from pathlib import Path

from evals import holdout18_code,nano11_gate,nano13_retention,nano18 as trial
from evals import nano19 as prior,nano19_collect as previous
from evals import nano20 as reference, nano20_worker as parent, nano20_collect as earlier_packets
from evals import nano21_collect as collect, nano21_controls as controls, nano21_worker as worker, unseen21
from evals import public,public_transfer,public_worker,unseen19,unseen20
from evals.nano12_controls import save
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest

HERE = Path(__file__).parent
GRADES = controls.FOLDER/"code-grades.json"
CODE_PIN = HERE/"nano21_sandbox.json"
RESULTS = HERE/"nano21_results.json"
ARMS = (parent.KEY,worker.KEY,controls.QWEN,parent.BASE,worker.BASE)
PAIRED = {"unseen":unseen19,"fresh":unseen20,"new":unseen21}


def inputs(name,cases,pin):
    data = collect.read(name,cases,pin)
    arms = [prior.unpack(k,data) for k in (worker.KEY,worker.BASE)]
    if name=="new":
        arms.extend(controls.read(cases,json.loads(controls.PINS.read_text())))
    return arms


def validate_sources(pin):
    frozen = digest(Path(unseen21.__file__))
    if any(pin["arms"][arm]["source"]["evals/unseen21.py"]!=frozen for arm in ("control","revised")):
        raise ValueError("Transfer data or expectations changed since training")
    if any(digest(HERE/file)!=sha for file,sha in pin["assessment"].items()):
        raise ValueError("Changed benchmark protocol")


def grade_code(pin):
    validate_sources(pin)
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
    # 2 new arms on 46 public and 36 earlier coding tasks, 5 arms on 20 new.
    if len(grades)!=264 or not all(type(v) is bool for v in grades.values()):
        raise ValueError("Incomplete code checks")
    save(GRADES,grades)
    save(CODE_PIN,dict(sha256=digest(GRADES)))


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
    result["versus_qwen"] = nano11_gate.paired(by_key[controls.QWEN]["cases"],after)
    if name in PAIRED:
        del result["versus_qwen"]["p"]
    return result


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
    earlier_rows = earlier_packets.read("retention",cases,parent.checked())
    before = reference.historical_baselines(cases)
    for i,(c,row,prior_row,a) in enumerate(zip(cases[:-1792],rows[:-1792],earlier_rows[:-1792],before,strict=True)):
        if parent.KEY in prior_row:
            check_answer(a,prior_row["previous"])
            a = prior_row[parent.KEY]
        if worker.KEY in row:
            check_answer(a,row["previous"])
        b = row.get(worker.KEY,a)
        count("reading" if i<24 else "history_excluding_expanded",worker.KEY in row,
              public_transfer.grade(c,a["answer"]),public_transfer.grade(c,b["answer"]))
    # Familiar successes are known only on rerun cases, so do not invent a total.
    for c,r,old,(_,q,expected) in zip(cases[-1792:],rows[-1792:],earlier_rows[-1792:],nano13_retention.turns(Tokenizer()),strict=True):
        if q!=c["prompt"]:
            raise ValueError("Changed familiar prompt")
        rerun = worker.KEY in r
        if rerun and parent.KEY in old:
            check_answer(old[parent.KEY],r["previous"])
        ok,now = (rerun and r[k]["answer"]==expected and r[k]["finish_reason"]=="stop"
                  for k in ("previous",worker.KEY))
        count("familiar",rerun,ok,now)
    for field in ("before","after"):
        del metrics["familiar"][field]
    for k in ("reading","history_excluding_expanded"):
        if metrics[k]["before"]!=baseline["retention"][k]["after"]:
            raise ValueError("Historical success count changed")
    return metrics


def prior_grades(module):
    pins = json.loads(module.RESULTS.read_text())
    return json.loads(public_worker.verified(module.GRADES,pins["files"][module.GRADES.name]))


def score(name, cases, arm, grades):
    if name not in PAIRED:
        trial.score(name, cases, arm, grades)
        return
    counts = Counter()
    for c, row in zip(cases, arm["cases"], strict=True):
        if c["suite"] == "implementation":
            passed = grades.pop(prior.sandbox_key(name, arm["model"], c, row))
        else:
            passed = PAIRED[name].grade(c, row["answer"])
        row.update(suite=c["suite"],prompt_sha256=public.digest(c["prompt"]),passed=passed)
        counts[c["suite"]] += passed
    arm.update(scores=dict(counts),passed=sum(counts.values()))


def previous_arms(name,cases,grades20,grades19,grades18):
    arms = reference.inputs(name, cases, parent.checked())
    for arm in arms:
        score(name,cases,arm,grades20)
    if name != "fresh":
        prior_models = reference.earlier(name,cases,grades19,grades18)
        arms.extend(a for a in prior_models if a["model"]==controls.QWEN)
    return [a for a in arms if a["model"] in ARMS]


def decision(record, language):
    groups = [record[k]["integrated"] for k in (*previous.old.PUBLIC,"unseen","fresh")]
    groups.extend(record["retention"].values())
    total = sum(record[k]["total"] for k in (*previous.old.PUBLIC,"unseen","fresh"))
    total += sum(g["total"] for g in record["retention"].values())
    if total!=4243 or record["new"]["total"]!=40:
        raise ValueError("Incomplete transfer or retention set")
    saved = dict(total=total,wins=sum(g["wins"] for g in groups),losses=sum(g["losses"] for g in groups))
    fresh = record["new"]
    transfer = {}
    for i,label in ((0,"integrated"), (3,"language")):
        a,b = ARMS[i:i+2]
        transfer[label] = (fresh["pairs"][b] > fresh["pairs"][a] and
            all(fresh["suites"][b][s] > fresh["suites"][a][s] for s in ("instruction","implementation")))
    raw_losses = sum(record[k]["language"]["losses"] for k in (*previous.old.PUBLIC,"unseen","fresh"))
    development = language["integrated"]["earlier"]
    if development["total"]!=384 or language["protected_total"]!=384 or language["familiar_total"]!=1792:
        raise ValueError("Incomplete development protection set")
    return dict(integrated_retention=saved, integrated_development=development,
                transfer=transfer, raw_previous_losses=raw_losses,
                raw_familiar_losses=language["vs_installed"]["losses"],
                eligible_for_replication=not (saved["losses"] or development["losses"] or raw_losses or language["vs_installed"]["losses"]
                    or language["vs_installed_dev"]["losses"]) and all(transfer.values()))


def assessment(pin):
    validate_sources(pin)
    baseline = json.loads(reference.RESULTS.read_text())
    if reference.assessment(parent.checked())!=baseline:
        raise ValueError("The 2.0 comparison changed")
    grades20, grades19, grades18 = map(prior_grades, (reference,prior,trial))
    grades = json.loads(public_worker.verified(GRADES, json.loads(CODE_PIN.read_text())["sha256"]))
    diagnostics = HERE/"nano21_language.json"
    language = json.loads(diagnostics.read_text())
    if language["weights"]!=pin["weights"] or language["source"]!=pin["assessment"]["nano21_language.py"]:
        raise ValueError("Diagnostic for a different fit")
    files = (worker.runtime.PIN,Path(__file__),collect.PINS,collect.ROUTES,controls.PINS,GRADES,CODE_PIN,
             reference.RESULTS,Path(collect.__file__),Path(controls.__file__),Path(unseen21.__file__),diagnostics)
    result = dict(files={p.name:digest(p) for p in files})
    for name,cases in collect.packets():
        if name=="retention":
            result[name]=retention(cases,collect.read(name,cases,pin),baseline)
            continue
        arms = inputs(name,cases,pin)
        for arm in arms:
            score(name,cases,arm,grades)
        if name!="new":
            arms.extend(previous_arms(name,cases,grades20,grades19,grades18))
        group = result[name] = summarize(name,cases,arms)
        if name!="new" and any(group["suites"][k]!=baseline[name]["suites"][k]
                              for k in (parent.KEY,parent.BASE,controls.QWEN)):
            raise ValueError("Previous suite results changed")
    if grades or grades20 or worker.checked()!=pin:
        raise ValueError("Unused submissions or changed model")
    result["decision"] = decision(result,language)
    return result


def public_table(record):
    lines = ["| Public sample | Nano 2.0 | Nano 2.1 | Raw Qwen3.5-4B (4-bit) |",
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
