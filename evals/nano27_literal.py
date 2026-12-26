"""Reproduce the post-trial check without executing submissions or fitting models."""
import json
from pathlib import Path

from evals import nano27 as first, nano27_collect as collect, nano27_retention as prior
from evals import nano27_transfer as transfer, nano26_grades as grades, unseen22
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano27 import literal, reading, runtime

REPORT = Path(__file__).with_suffix(".json")
CHECK = "axiom-nano-2.7-literal"


def review(module):
    module.verify()
    return module.Decoder(None,json.loads(runtime.PARAMS.read_text()))


def actions(policy,tok,case,before,choice):
    limit = prior.history.cap(case)
    plain = runtime.Decoder(None,policy.params)
    original = prior.transition(plain,tok,case,before,choice,first.KEY,limit)
    revised = prior.transition(policy,tok,case,before,choice,first.KEY,limit)
    if original!=revised and (choice.kind!="language" or before!=original or revised["route"]!="literal"):
        raise ValueError("Unexpected decision change")
    return original,revised


def inputs():
    tasks,candidate,reference,_,packet,runs = collect.read()
    groups,controls,_,_ = collect.old.read()
    restored = prior.recovery.apply(groups,controls)
    arms = first.assemble(tasks,candidate,reference,restored)
    return tasks,arms,packet,runs,prior.recent(groups,restored)


def historical(policy,records):
    """Only the application rule changed. The first run contains every eligible draft."""
    tasks,arms,packet,runs,recent = records
    earlier = prior.change_log()
    earlier["total"]=len(packet)
    expected = prior.history.proposals([c for _,c in packet],policy)
    for (i,tok,ids,_,offer),row in zip(expected,runs,strict=True):
        name,c = packet[i]
        if row["index"]!=i or row["before"]["id"]!=c["id"] or row["before"]["prompt_tokens"]!=len(ids):
            raise ValueError("Changed history")
        earlier["proposals"]+=1
        a,b = actions(policy,tok,c,row["before"],offer)
        prior.update(earlier,name,c,a,b)
    tok = first.nano.Tokenizer()
    logs = dict(history=earlier,recent=prior.change_log(),public=prior.change_log(),
                fresh=prior.change_log(),confirm=prior.change_log())
    for name,(cases,replies) in list(recent.items())+[(k,(v,arms[first.BASE][k])) for k,v in tasks.items()]:
        label = "recent" if name in recent else "public" if name in collect.old.PUBLIC else name
        log = logs[label]
        for i,(c,reply) in enumerate(zip(cases,replies,strict=True)):
            ids = first.nano.prompt_ids(tok,c["prompt"],first.CAP)
            offer = policy.propose(tok.decode(ids[2:-1]))
            a,b = actions(policy,tok,c,reply,offer)
            if label!="recent" and a!=arms[first.KEY][name][i]:
                raise ValueError("Original response did not reproduce")
            log["total"]+=1
            log["proposals"]+=offer is not None
            prior.update(log,name,c,a,b,label!="public")
    return logs


def assess(rows,arms,policy):
    tok = first.nano.Tokenizer()
    results = {k:[] for k in (*collect.MODELS,CHECK)}
    for i,c in enumerate(rows):
        ids = first.nano.prompt_ids(tok,c["prompt"],first.CAP)
        if any(arms[k][i]["prompt_tokens"]!=len(ids) for k in collect.MODELS if k!=collect.QWEN):
            raise ValueError("Different Nano prompts")
        choice = policy.propose(tok.decode(ids[2:-1]))
        before = arms[first.BASE][i]
        original,new = actions(policy,tok,c,before,choice)
        strict = prior.transition(policy,tok,c,before,choice,first.STRICT)
        if original!=arms[first.KEY][i] or strict!=arms[first.STRICT][i]:
            raise ValueError("Stored answer differs from independent replay")
        for k,v in results.items():
            row = new if k==CHECK else arms[k][i]
            v.append(dict(id=c["id"],suite=c["suite"],passed=unseen22.grade(c,row["answer"])))
    pairs = {k:grades.nano19.paired_cases(v) for k,v in results.items()}
    for group in pairs.values():
        for r,case in zip(group,rows[::2],strict=True):
            r["id"]=case["pair"]
    report = dict(total=len(rows),pairs=len(rows)//2,
                  counts={k:sum(r["passed"] for r in v) for k,v in results.items()},
                  complete={k:sum(r["passed"] for r in v) for k,v in pairs.items()})
    for key in (first.KEY,first.BASE,collect.QWEN):
        delta = grades._change(results[key],results[CHECK],cluster=True,track=key!=collect.QWEN)
        delta["paired"]=grades._change(pairs[key],pairs[CHECK],track=key!=collect.QWEN)
        report[key]=delta
    return report


def experiment(rows,arms,module,records):
    policy = review(module)
    result = assess(rows,arms,policy)
    replay = historical(policy,records)
    passed = (json.loads(first.REPORT.read_text())["decision"]["integrated"]["passed"]
              and all(not v["losses"] and not v["pending"] for v in replay.values())
              and all(result[k]["gains"]>0 and result[k]["losses"]==0
                      and result[k]["paired"]["delta_pp"]>0 for k in (first.KEY,first.BASE)))
    print(module.__name__,result["counts"],result["complete"],"passed",passed,flush=True)
    return dict(pin=module.verify(),exposed=replay,independent=result,passed=passed)


def main():
    rows,arms = transfer.read()
    records = inputs()
    record = dict(first=digest(transfer.PINS),source=digest(Path(__file__)),promote=False,
                  trial=experiment(rows,arms,literal,records),
                  conservative=experiment(rows,arms,reading,records))
    if not REPORT.exists():
        save(REPORT,record)
    if json.loads(REPORT.read_text())!=record:
        raise ValueError("Changed follow-up result")


if __name__=="__main__":
    main()
