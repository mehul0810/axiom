"""Recompute each numerical intervention and count lost answers, even on net gains."""
import json
import math

from evals import nano27_retention as parent,public_worker
from evals.nano28_collect import controls,prev,old,runtime,worker


def transition(model,tok,case,reply,proposal,limit):
    draft = reply["answer"],reply["finish_reason"]=="stop",reply["generation_tokens"],reply["route"]
    result = model.apply(tok,draft,proposal,limit)
    if (type(result[2]) is not int or not 0<result[2]<=limit or
            result!=draft and (not result[1] or result[2]!=draft[2]+len(tok.encode(result[0]))+1)):
        raise ValueError("Invalid cumulative output cost")
    return dict(id=case["id"],prompt_tokens=reply["prompt_tokens"],**worker.completion(*result))


def reference():
    # Rebuild the conservative reading path from the original, sealed 2.6
    # answers. The 2.7 release included a subsequent language correction.
    tasks,arms,packet,attempts,recent = controls.check.inputs()
    policy = controls.check.review(controls.reading)
    tok = worker.nano.Tokenizer()
    def restored(cases,replies):
        for case,row in zip(cases,replies,strict=True):
            ids = worker.nano.prompt_ids(tok,case["prompt"],worker.CAP)
            choice = policy.propose(tok.decode(ids[2:-1]))
            yield parent.transition(policy,tok,case,row,choice,prev.worker.KEY)

    public_rows = {worker.BASE:{},worker.OLD:{},controls.QWEN:{}}
    for name in old.PUBLIC:
        responses = list(restored(tasks[name],arms[prev.worker.BASE][name]))
        if responses!=arms[prev.worker.KEY][name]:
            raise ValueError("Different 2.7 public reference")
        public_rows[worker.BASE][name]=responses
        public_rows[worker.OLD][name]=arms[prev.worker.RAW][name]
        public_rows[controls.QWEN][name]=arms[controls.QWEN][name]
    recorded = {}
    for entry in attempts:
        i = entry["index"]
        case = packet[i][1]
        limit = old.history.cap(case)
        ids = worker.nano.prompt_ids(tok,case["prompt"],limit)
        offer = policy.propose(tok.decode(ids[2:-1]))
        recorded[i]=parent.transition(policy,tok,case,entry["before"],offer,prev.worker.KEY,limit)
    additional = [(name,c,r) for name,(cases,replies) in recent.items()
                  for c,r in zip(cases,replies,strict=True)]
    for k in controls.SAMPLES:
        additional.extend(("nano27",c,r) for c,r in zip(tasks[k],arms[prev.worker.BASE][k],strict=True))
    rows,transfer = controls.transfer.read()
    additional.extend(("nano27",c,r) for c,r in zip(rows,transfer[prev.worker.BASE],strict=True))
    for i,(name,c,r) in enumerate(additional,len(packet)):
        recorded[i]=next(restored([c],[r]))
    earlier = packet+[(name,c) for name,c,_ in additional]
    return tasks,public_rows,earlier,recorded


def replay(model,packet,attempts,recorded):
    logs = {k:dict(parent.change_log(),total=n,matched=0) for k,n in
            (("history",6029),("recent",600),("last",420))}
    if len(packet)!=sum(x["total"] for x in logs.values()):
        raise ValueError("Incomplete archive")
    wanted = old.history.proposals([c for _,c in packet],model)
    for (i,tok,ids,cap,offer),row in zip(wanted,attempts,strict=True):
        name,case = packet[i]
        before = row["before"]
        if (type(row["index"]) is not int or row["index"]!=i or before["id"]!=case["id"]
                or before["prompt_tokens"]!=len(ids) or before["finish_reason"] not in ("stop","length")
                or type(before["generation_tokens"]) is not int or not 0<before["generation_tokens"]<=cap
                or before["finish_reason"]=="length" and before["generation_tokens"]!=cap):
            raise ValueError("Mismatched historical response")
        log = logs["history" if i<6029 else "recent" if i<6629 else "last"]
        if i in recorded:
            if recorded[i]!=before:
                raise ValueError("Historical control differs from sealed reply")
            log["matched"]+=1
        after = transition(model,tok,case,before,offer,cap)
        log["proposals"]+=1
        parent.update(log,name,case,before,after,recent=i>=6029)
    return logs


def raw(run):
    pin = json.loads(prev.PINS.read_text())
    earlier = json.loads(public_worker.verified(prev.CACHE/"retention.json",pin["runs"]["retention"]))
    if earlier["identity"]!=pin["identity"]:
        raise ValueError("Unverified prior retention record")
    before,after = earlier["run"],run["hits"]
    sizes = old.old.retention.raw.TOTALS
    if set(before)!=set(after) or set(before)!=set(sizes):
        raise ValueError("Unmatched prior tasks")
    groups = {}
    for name,size in sizes.items():
        for indices in (before[name],after[name]):
            if indices!=sorted(set(indices)) or any(type(i) is not int or not 0<=i<size for i in indices):
                raise ValueError("Invalid raw retention IDs")
        a,b = set(before[name]),set(after[name])
        groups[name]=dict(total=size,before=len(a),after=len(b),gains=len(b-a),losses=len(a-b),
                          lost_ids=sorted(a-b))
    totals = {k:sum(v[k] for v in groups.values()) for k in ("total","before","after","gains","losses")}
    lengths = run["lengths"]
    validation = json.loads(runtime.HERE.joinpath("data.json").read_text())["inventory"]["test"]
    if (totals["before"]!=1057 or len(lengths)!=validation["rows"] or sum(lengths)!=validation["targets"]
            or any(len(run[k])!=len(lengths) or not all(math.isfinite(v) and v>0 for v in run[k])
                   for k in ("before","after"))):
        raise ValueError("Changed comparison corpus")
    loss = {k:sum(run[k])/sum(lengths) for k in ("before","after")}
    return dict(groups=groups,**totals,prose=dict(**validation,**loss))
