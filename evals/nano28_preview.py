"""Grade the final safeguards as an exploratory replay, including every discarded edit."""
import json
from pathlib import Path

from evals import nano28_followup as follow,public_worker,public
from evals.nano28 import BASE,KEY,RAW,MODELS,old,controls,nano,retention,grades
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano28 import preview

REPORT = Path(__file__).with_suffix(".json")


def replay(cases,drafts,first,final,packet=None,public_cases=False):
    """A stricter policy can only keep the draft or reproduce an earlier edit."""
    tok = nano.Tokenizer()
    outputs = {}
    counts = dict(total=len(cases),eligible=0,skipped=0,changed=0,restored=0)
    dropped = retention.parent.change_log()
    dropped["total"]=len(cases)
    for i,c in enumerate(cases):
        cap = old.history.cap(c)
        ids = nano.prompt_ids(tok,c["prompt"],cap)
        text = tok.decode(ids[2:-1])
        offer,safe = first.propose(text),final.propose(text)
        if safe is not None and safe!=offer:
            raise ValueError("Unexpected additional intervention")
        if offer is None:
            continue
        counts["eligible"]+=1
        if i not in drafts:
            raise ValueError("Missing eligible draft")
        before = drafts[i]
        if before["id"]!=c["id"] or before["prompt_tokens"]!=len(ids):
            raise ValueError("Wrong eligible draft")
        original = retention.transition(first,tok,c,before,offer,cap)
        current = retention.transition(final,tok,c,before,safe,cap)
        if current not in (before,original):
            raise ValueError("Different replacement would require new first answers")
        counts["skipped"]+=int(safe is None)
        counts["changed"]+=int(current!=before)
        counts["restored"]+=int(original!=current)
        if current!=original:
            name = packet[i][0] if packet is not None else "holdout" if public_cases else "independent"
            retention.parent.update(dropped,name,c,original,current,
                                    recent=not public_cases and (packet is None or i>=6029))
        outputs[i]=current
    counts["vs_bounded"]=dropped
    if packet is not None and set(outputs)!=set(drafts):
        raise ValueError("Unexpected archived draft")
    return counts,outputs


def comparison(cases,answers,first,final):
    counts,changed = replay(cases,dict(enumerate(answers[BASE])),first,final)
    answers[KEY]=[changed.get(i,r) for i,r in enumerate(answers[BASE])]
    results = {}
    for key in MODELS:
        arm = grades.nano24_grades.fresh_score("replay",cases,key,answers[key],{})
        grades.gate.recount(cases,arm,regrade=False)
        results[key]=arm["cases"]
    report = follow.trial.compare(cases,results,True)
    report["coverage"]=counts
    report["tasks"]={}
    for kind in sorted({c["task"] for c in cases}):
        ids = [i for i,c in enumerate(cases) if c["task"]==kind]
        report["tasks"][kind]=follow.trial.compare([cases[i] for i in ids],
            {k:[r[i] for i in ids] for k,r in results.items()},kind=="language")
    return report


def public_check(tasks,first,final):
    prev = controls.previous
    pins = json.loads(prev.PINS.read_text())
    saved = json.loads(public_worker.verified(prev.CACHE/"candidate.json",pins["runs"]["candidate"]))
    original = prev.packets()
    if (saved["identity"]!=pins["identity"] or public.digest(original)!=pins["identity"]["tasks"]
            or any(original[k]!=tasks[k] for k in old.PUBLIC)):
        raise ValueError("Public reference changed")
    arms = {k:{} for k in prev.CANDIDATES}
    old.partition(arms,original,saved["run"],prev.CANDIDATES)
    cases = [c for name in old.PUBLIC for c in tasks[name]]
    baseline = [r for name in old.PUBLIC for r in arms[prev.worker.KEY][name]]
    counts,_ = replay(cases,dict(enumerate(baseline)),first,final,public_cases=True)
    if counts["changed"] or counts["restored"] or counts["total"]!=143:
        raise ValueError("Public changes require new grading")
    return counts


def main():
    stamp = preview.verify()
    extra = follow.extra
    rows,arms,midpoint,history,_ = extra.read()
    earlier = json.loads(follow.REPORT.read_text())
    if (earlier["first"]!=digest(extra.PINS) or any(
            digest(extra.prepare.prior.old.ROOT/k)!=v for k,v in earlier["files"].items())):
        raise ValueError("Archived evidence changed")
    first = extra.reader()
    final = preview.Decoder(None,first.params)
    tasks = extra.trial.collect.packets()[0]
    raw = {RAW:{}}
    old.partition(raw,tasks,midpoint,[RAW])
    check = public_check(tasks,first,final)
    scores = {}
    for name in controls.SAMPLES:
        inputs = {k:v["cases"] for k,v in controls.read(name).items()}
        inputs[RAW]=raw[RAW][name]
        scores[name]=comparison(tasks[name],inputs,first,final)
    scores["transfer"]=comparison(rows,{k:v["cases"] for k,v in arms.items()},first,final)
    packet = extra.trial.collect.history()
    archive = {r["index"]:r["before"] for r in history}
    counts,current = replay([c for _,c in packet],archive,first,final,packet)
    logs = dict(history=retention.parent.change_log(),recent=retention.parent.change_log(),
                last=retention.parent.change_log())
    for i,(name,case) in enumerate(packet):
        log = logs["history" if i<6029 else "recent" if i<6629 else "last"]
        log["total"]+=1
        if i in current:
            log["proposals"]+=1
            retention.parent.update(log,name,case,archive[i],current[i],i>=6029)
    if (preview.verify()!=stamp or len(packet)!=7049 or
            len(archive)!=sum(r["matched"] for r in earlier["history"].values())):
        raise ValueError("Incomplete preview audit")
    protected = (not any(r["losses"] or r["pending"] for r in logs.values())
                 and not any(s["integrated"]["losses"] for s in scores.values())
                 and not earlier["replay"]["public"]["integrated"]["losses"])
    record = dict(model=stamp,source=digest(Path(__file__)),first=digest(extra.PINS),
                  prior=digest(follow.REPORT),public=check,scores=scores,history=logs,
                  archive=counts,retained=protected,promote=False)
    if not REPORT.exists():
        save(REPORT,record)
    if json.loads(REPORT.read_text())!=record:
        raise ValueError("Different preview audit")
    print("History",logs)
    for k,s in scores.items():
        print(k,s["counts"],s["coverage"])
    print("Retained",protected)


if __name__=="__main__":
    main()
