"""Recount the audited original trial, post-trial replay and independent third sample."""
import argparse
import json
from pathlib import Path

from evals import nano28 as trial,nano28_extra as extra,nano28_audit as audit,public_worker
from evals.nano12_controls import save
from evals.nano28 import BASE,OLD,KEY,RAW,CAP,QWEN,MODELS,old,retention,nano,controls,grades
from model.nano11.sources import digest

REPORT = Path(__file__).with_suffix(".json")
VERDICTS = extra.CACHE/"verdicts.json"


def standalone(rows,arms,model):
    """All five first responses are sealed on this independently written sample."""
    tok = nano.Tokenizer()
    results = {}
    for k in MODELS:
        answers = arms[k]["cases"]
        if any(type(r["generation_tokens"]) is not int or type(r["prompt_tokens"]) is not int
               or k in (OLD,RAW) and r["route"]!="language" for r in answers):
            raise ValueError("Invalid first response or route")
        scored = grades.nano24_grades.fresh_score("transfer",rows,k,answers,{})
        grades.gate.recount(rows,scored,regrade=False)
        results[k]=scored["cases"]
    for i,c in enumerate(rows):
        ids = nano.prompt_ids(tok,c["prompt"],CAP)
        if any(results[k][i]["prompt_tokens"]!=len(ids) for k in MODELS if k!=QWEN):
            raise ValueError("Unmatched prompts")
        offer = model.propose(tok.decode(ids[2:-1]))
        prior = arms[BASE]["cases"][i]
        if arms[KEY]["cases"][i]!=retention.transition(model,tok,c,prior,offer,CAP):
            raise ValueError("Non-reproducible follow-up decision")
    report = trial.compare(rows,results,True)
    report["tasks"]={t:trial.compare(rows[i::2],{k:v[i::2] for k,v in results.items()})
                     for i,t in enumerate(("extraction","calculation"))}
    return report


def restore(tasks,arms,middle,model):
    updates = {k:{} for k in MODELS}
    old.partition(updates,tasks,middle,[RAW])
    tok = nano.Tokenizer()
    for name,cases in tasks.items():
        for k in controls.BASES:
            updates[k][name]=arms[k][name]
        updates[KEY][name]=[]
        controls.validate(cases,dict(model=RAW,cases=updates[RAW][name]),RAW)
        for c,prior,raw in zip(cases,arms[BASE][name],updates[RAW][name],strict=True):
            ids = nano.prompt_ids(tok,c["prompt"],CAP)
            if (raw["route"]!="language" or raw["prompt_tokens"]!=len(ids)
                    or type(raw["generation_tokens"]) is not int or type(raw["prompt_tokens"]) is not int):
                raise ValueError("Unexpected midpoint generation")
            offer = model.propose(tok.decode(ids[2:-1]))
            updates[KEY][name].append(retention.transition(model,tok,c,prior,offer,CAP))
    return updates


def verdicts(tasks,arms,original,grade,expected):
    items = trial.submissions(tasks,arms)
    prior = json.loads(public_worker.verified(trial.VERDICTS,original["verdicts"]))
    if prior["first"]!=original["first"]:
        raise ValueError("Unrelated code evidence")
    # Only new program texts for the same task and grader require execution.
    added = {k:v for k,v in items.items() if k not in prior["answers"]}
    if grade and not VERDICTS.exists():
        print("New code submissions",len(added),flush=True)
        save(VERDICTS,dict(first=digest(extra.PINS),**trial.execution.verdicts(added)))
    sha = digest(VERDICTS) if grade else expected["verdicts"]
    data = json.loads(public_worker.verified(VERDICTS,sha))
    if data["first"]!=digest(extra.PINS) or set(data["answers"])!=set(added):
        raise ValueError("Unmatched additional verdicts")
    votes = {k:v for k,v in prior["answers"].items() if k in items}
    return dict(votes,**data["answers"]),sha,len(added),data["distinct"]


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    stamp = digest(extra.PINS)
    expected = {} if grade else json.loads(REPORT.read_text())
    original = json.loads(trial.REPORT.read_text())
    if (original["first"]!=digest(trial.collect.PINS) or any(
            digest(extra.prepare.prior.old.ROOT/path)!=sha for path,sha in original["files"].items())):
        raise ValueError("Changed original trial")
    rows,transfer,middle,new_attempts,run = extra.read()
    model = extra.reader()
    independent = standalone(rows,transfer,model)
    tasks,candidates,packet,attempts,first_run = trial.collect.read()
    print("Checking both archives",flush=True)
    older,reference,earlier,recorded = retention.reference()
    if earlier!=packet or any(older[k]!=tasks[k] for k in old.PUBLIC):
        raise ValueError("Unmatched prior cases")
    missing = sorted({r["index"] for r in attempts+new_attempts}-recorded.keys())
    recorded.update(audit.restore(packet,missing))
    first_model = trial.runtime.Decoder(None,model.params)
    arms,coverage = trial.assemble(tasks,candidates,reference,first_model)
    initial = audit.replay(first_model,packet,attempts,recorded)
    first_votes = json.loads(public_worker.verified(trial.VERDICTS,original["verdicts"]))["answers"]
    if (audit.raw(first_run)!=original["raw"] or coverage!=original["coverage"]
            or trial.score(tasks,arms,first_votes)!=original["scores"]
            or trial.decision(original["scores"],initial,original["raw"])!=original["decision"]
            or any(dict(log,matched=original["history"][k]["matched"])!=original["history"][k]
                   for k,log in initial.items())):
        raise ValueError("Original comparison changed under audit")
    logs = audit.replay(model,packet,new_attempts,recorded)
    raw = audit.raw(run)
    updated = restore(tasks,arms,middle,model)
    votes,sha,added,distinct = verdicts(tasks,updated,original,grade,expected)
    scores = trial.score(tasks,updated,votes)
    for k in controls.BASES:
        for group in ("public",*controls.SAMPLES):
            if scores[group]["counts"][k]!=original["scores"][group]["counts"][k]:
                raise ValueError("Changed comparison reference")
    decision = trial.decision(scores,logs,raw)
    for k in ("integrated","raw"):
        checks = decision[k]["checks"]
        checks.update(transfer=independent[k]["losses"]==0,
                      transfer_calculation=independent["tasks"]["calculation"][k]["delta_pp"]>0)
        decision[k]["passed"]=all(checks.values())
    if stamp!=digest(extra.PINS):
        raise ValueError("Changed follow-up identity")
    files = extra.prepare.prior.old.files([Path(__file__),Path(audit.__file__),audit.PIN,trial.REPORT,
                                          Path(extra.__file__),extra.bounded.PIN])
    result = dict(first=stamp,files=files,verdicts=sha,new_submissions=added,distinct=distinct,
                  models={KEY:"bounded",RAW:"midpoint"},rechecked=len(missing),original_history=initial,replay=scores,
                  independent=independent,history=logs,raw=raw,decision=decision)
    if grade:
        save(REPORT,result)
    if result!=json.loads(REPORT.read_text()):
        raise ValueError("Recount disagrees with original evidence")
    for k in ("public",*controls.SAMPLES):
        print(k,scores[k]["counts"])
    print("Transfer",independent["counts"],independent["complete"])
    print("Checks",decision)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grade",action="store_true",help="execute any new code submissions once")
    assess(parser.parse_args().grade)
