"""Paired transition checks on the same archived items, including each lost success."""
import json

from evals import nano26_recovery as recovery, public_worker, unseen22
from evals.nano27_collect import controls, old, worker, runtime

history = old.history
POLICIES = (worker.KEY,worker.STRICT)


def raw(pins, runs):
    before = json.loads(public_worker.verified(old.CACHE/"retention.json",pins["retention"]))
    prior = before["run"][old.worker.RAW]
    sizes = old.old.retention.raw.TOTALS
    if before["identity"]!=pins["identity"] or set(runs)!=set(prior) or set(runs)!=set(sizes):
        raise ValueError("Invalid retention controls")
    groups = {}
    for name,size in sizes.items():
        for hits in (prior[name],runs[name]):
            if hits!=sorted(set(hits)) or any(type(i) is not int or not 0<=i<size for i in hits):
                raise ValueError("Invalid raw retention IDs")
        a,b = set(prior[name]),set(runs[name])
        groups[name] = dict(total=size,before=len(a),after=len(b),gains=len(b-a),
                            losses=len(a-b),lost_ids=sorted(a-b))
    return dict(groups=groups,**{k:sum(r[k] for r in groups.values())
                                for k in ("total","before","after","gains","losses")})


def policy():
    runtime.verify()
    return runtime.Decoder(None,json.loads(runtime.PARAMS.read_text()))


def transition(model,tok,case,reply,proposal,key,limit=worker.CAP):
    prior = (reply["answer"],reply["finish_reason"]=="stop",reply["generation_tokens"],reply["route"])
    after = model.apply(tok,prior,proposal,limit,strict=key==worker.STRICT)
    if (not 0<after[2]<=limit or type(after[2]) is not int or
            after!=prior and (not after[1] or after[2]!=prior[2]+len(tok.encode(after[0]))+1)):
        raise ValueError("Incorrect cumulative output budget")
    return dict(id=case["id"],prompt_tokens=reply["prompt_tokens"],**worker.completion(*after))


def recent(tasks,restored):
    cf, gc = controls.repeat,controls.check
    rows = cf.confirm26.cases()
    parents = cf.verified(rows,json.loads(cf.PINS.read_text()))
    repeat = recovery.apply(dict(reading=rows),parents)
    checks = gc.freshguard26.cases()
    _,confirmed = gc.checked(checks,json.loads(gc.PINS.read_text()))
    groups = {k:(tasks[k],restored[old.worker.KEY][k]) for k in old.grades.FRESH}
    groups.update(repeat=(rows,repeat[old.worker.KEY]["reading"]),
                  check=(checks,confirmed[old.worker.KEY]["check"]))
    if sum(len(v[0]) for v in groups.values())!=600:
        raise ValueError("Incomplete additional 2.6 checks")
    return groups


def change_log():
    return dict(total=0,proposals=0,changed=0,gains=0,losses=0,pending=0,lost_ids=[],pending_ids=[])


def update(log, name, case, before, after, recent=False):
    if before == after:
        return
    log["changed"]+=1
    if "previous" in case or history.is_code(case):
        # A blind or executable change cannot be cleared by literal comparison.
        log["pending"]+=1
        log["pending_ids"].append([name,case["id"]])
        return

    def passed(row):
        if recent:
            return unseen22.grade(case,row["answer"])
        return history.grade_one(name,case,row,{})
    a,b = passed(before),passed(after)
    if type(a) is not bool or type(b) is not bool:
        raise ValueError("Invalid historical grade")
    if a and not b:
        log["losses"]+=1
        log["lost_ids"].append([name,case["id"]])
    if b and not a:
        log["gains"]+=1


def integrated(tasks, runs, groups, pins):
    model = policy()
    logs = {key:dict(history=change_log(),recent=change_log()) for key in POLICIES}
    # Guarded 2.6 changed just two archived answers. Compare its other first
    # answers to the pinned 2.5 records where those records are available.
    old_run = json.loads(public_worker.verified(history.path(),pins["history"]))
    if old_run["packet"] != old.public.digest(tasks) or old_run["identity"]!=pins["identity"]:
        raise ValueError("History order changed")
    inherited, attempts = {},[]
    for r in old_run["proposals"]:
        restored = recovery.restore(tasks[r["index"]][1]["prompt"],r["before"],r["after"])
        if restored!=r["before"]:
            inherited[r["index"]]=restored
    if len(inherited)!=json.loads(recovery.REPORT.read_text())["history"]["rerouted"]:
        raise ValueError("Guarded decision history changed")
    wanted = history.proposals([c for _,c in tasks],model)
    for (i,tok,ids,cap,proposal),r in zip(wanted,runs,strict=True):
        name,case = tasks[i]
        before = r["before"]
        if (type(r["index"]) is not int or r["index"]!=i or before["id"]!=case["id"]
                or before["prompt_tokens"]!=len(ids) or before["finish_reason"] not in ("stop","length")
                or before["finish_reason"]=="length" and before["generation_tokens"]!=cap):
            raise ValueError("Changed historical request or response")
        fields = {k:before[k] for k in history.trial.old.FIELDS}
        if i in inherited:
            if fields!=inherited[i]:
                raise ValueError("Guarded answer did not reproduce")
        else:
            attempts.append((name,case,dict(before=fields)))
        for key in POLICIES:
            after = transition(model,tok,case,before,proposal,key,cap)
            log = logs[key]["history"]
            log["proposals"]+=1
            update(log,name,case,before,after)
    history.prior_answers(history.inputs(),attempts)
    tok = worker.nano.Tokenizer()
    for key in POLICIES:
        logs[key]["history"]["total"]=len(tasks)
    for name,(cases,replies) in groups.items():
        for case,before in zip(cases,replies,strict=True):
            ids = worker.nano.prompt_ids(tok,case["prompt"],worker.CAP)
            if before["id"]!=case["id"] or before["prompt_tokens"]!=len(ids):
                raise ValueError("Unmatched 2.6 control")
            proposal = model.propose(tok.decode(ids[2:-1]))
            for key in POLICIES:
                log = logs[key]["recent"]
                log["total"]+=1
                log["proposals"]+=proposal is not None
                after = transition(model,tok,case,before,proposal,key)
                update(log,name,case,before,after,True)
    return logs
