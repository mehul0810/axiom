"""Verify the post-trial compatibility replay without running any submitted code."""
from collections import Counter
import json
from pathlib import Path

from evals import nano11_gate,nano18 as trial,nano18_collect as first,nano18_controls as controls
from evals import nano18_guard_collect as capture,public,public_worker
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano18 import guard

RESULTS = Path(__file__).with_name("nano18_guard_results.json")
KEY = "axiom-nano-"+guard.VERSION


def check_route(case,row,original):
    veto = guard.protect(case["prompt"],row["trial"])
    expected = "parent" if veto else row["trial"]
    if (row["route"]!=expected or row["trial"]!=original["route"]
            or row["id"]!=original["id"] or original["id"]!=case["id"]
            or row["prompt_tokens"]!=original["prompt_tokens"]):
        raise ValueError("Unexpected route or input")
    return veto


def check_answer(row,expected):
    if any(row["guarded"][k]!=expected[k] for k in trial.COMPLETION):
        raise ValueError("Changed completion on an identical path")


def fresh(cases,rows,hashes):
    if len(cases)!=24 or set(hashes)!=set(controls.CONTROLS):
        raise ValueError("Incomplete independent reading test")
    arms = []
    for key in controls.CONTROLS:
        path = controls.DIRECTORY/"guard"/(key+".json")
        arms.append(controls.validate(key,json.loads(public_worker.verified(path,hashes[key])),cases))
    for key,field in ((trial.worker.KEYS[-1],"original"),(KEY,"guarded")):
        arms.append(dict(model=key,cases=[dict(id=r["id"],prompt_tokens=r["prompt_tokens"],
                                               **r[field]) for r in rows]))
    for c,r,parent in zip(cases,rows,arms[-3]["cases"],strict=True):
        veto = check_route(c,r,dict(route=r["trial"],id=c["id"],prompt_tokens=parent["prompt_tokens"]))
        check_answer(r,parent if veto or r["route"]=="parent" else r["original"])
        if r["trial"]=="parent" and any(r["original"][k]!=parent[k] for k in trial.COMPLETION):
            raise ValueError("Parent changed")
    scores = {}
    for arm in arms:
        trial.score("history",cases,arm,{})
        answers = arm["cases"]
        pairs = sum(a["passed"] and b["passed"] for a,b in zip(answers[::2],answers[1::2],strict=True))
        scores[arm["model"]] = dict(passed=arm["passed"],pairs=pairs)
    return dict(counts=scores,paired=nano11_gate.paired(arms[-3]["cases"],arms[-1]["cases"]))


def public_replay(name,cases,rows,pin,grades):
    old = trial.previous(name,cases)[-1] if name=="expanded" else controls.read(name,cases)[-1]
    if name!="expanded":
        trial.score(name,cases,old,grades)
    candidate = first.read(name,cases,pin)[-1]
    trial.score(name,cases,candidate,grades)
    saved = []
    for c,row,original,parent in zip(cases,rows,candidate["cases"],old["cases"],strict=True):
        veto = check_route(c,row,original)
        expected = parent if veto else original
        check_answer(row,expected)
        # Exact text, token count and stop match. Reuse the pinned verdict,
        # including failures. Never give new credit for a parser-only match.
        saved.append(dict(expected,route=row["route"]))
    scores = Counter()
    for row in saved:
        scores[row["suite"]]+=row["passed"]
    return dict(passed=sum(scores.values()),scores=scores,paired=nano11_gate.paired(old["cases"],saved),
                same=sum(r["answer"]==a["answer"] for r,a in zip(saved,candidate["cases"],strict=True)),
                vetoes=sum(r["trial"]!=r["route"] for r in rows))


def history(cases,rows,pin):
    previous = first.read("history",cases,pin)[0]["cases"]
    offset = 0
    result = Counter()
    for name,source in first.HISTORY.items():
        group = source()
        parents = trial.previous(name,group)[-1]["cases"]
        new = []
        for case,parent in zip(group,parents,strict=True):
            original = previous[offset]
            row = rows[offset]
            veto = check_route(case,row,original)
            if veto!=("guarded" in row):
                raise ValueError("Unverified deferral")
            if veto:
                check_answer(row,parent)
            trial.match(original,parent,cached=True)
            new.append(parent.copy() if veto else original)
            result["vetoes"]+=veto
            offset+=1
        arm = dict(cases=new)
        trial.score("history",group,arm,{})
        changes = nano11_gate.paired(parents,new)
        result.update(total=len(group),passed=arm["passed"],wins=changes["wins"],losses=changes["losses"])
    if offset!=len(cases):
        raise ValueError("Incomplete history")
    return result


def assessment():
    pin = trial.worker.checked()
    identity = capture.worker.identity()
    hashes = json.loads(capture.PINS.read_text())
    inputs = capture.prompts()
    data = {m:capture.read(m,inputs[m],hashes,identity) for m in capture.MODES}
    base = json.loads(trial.RESULTS.read_text())
    for path in (trial.GRADES,trial.FAMILIAR,first.FIRST,controls.PINS,trial.prior.RESULTS,guard.runtime.PIN):
        if digest(path)!=base["files"][path.name]:
            raise ValueError("Original trial changed")
    grades = json.loads(public_worker.verified(trial.GRADES,base["files"][trial.GRADES.name]))
    result = dict(identity=identity,trial=digest(trial.RESULTS),first=digest(capture.PINS),
                  fresh=fresh(inputs["fresh"],data["fresh"],hashes["controls"]))
    offset = 0
    for name,cases in first.packets():
        if name=="history":
            remaining = data["retention"]
            history_result = history(cases,remaining[:len(cases)],pin)
            familiar = remaining[len(cases):]
            if (len(familiar)!=1792 or trial.familiar(pin)["affected"]!=0
                    or any(r["route"]!=r["trial"] or r["route"]!="parent" or "guarded" in r for r in familiar)):
                raise ValueError("Unexpected change on familiar prompts")
            result["familiar_unchanged"] = len(familiar)
        else:
            rows = data["public"][offset:offset+len(cases)]
            result[name] = public_replay(name,cases,rows,pin,grades)
            offset+=len(cases)
    if offset!=143 or len(data["public"])!=offset:
        raise ValueError("Incomplete replay")
    expanded = result["expanded"]
    history_result.update(total=70,passed=expanded["passed"],vetoes=expanded["vetoes"],
                          wins=expanded["paired"]["wins"],losses=expanded["paired"]["losses"])
    if (history_result["total"]!=2246 or history_result["passed"]!=base["summary"]["history"]["before"]
            +history_result["wins"]-history_result["losses"]):
        raise ValueError("Incomplete retention comparison")
    result["history"] = history_result
    result["retained"] = history_result["losses"]==0
    return result


if __name__=="__main__":
    record = assessment()
    if not RESULTS.exists():
        save(RESULTS,record)
    if json.loads(RESULTS.read_text())!=record:
        raise ValueError("Guarded results changed")
    print(json.dumps(record,indent=2))
