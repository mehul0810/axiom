"""Independent recount with the original score functions and separate evidence."""
import argparse
import json
from pathlib import Path

from evals import nano29 as trial, nano29_repeat as repeat, nano29_transfer as transfer
from evals.nano29_collect import BASE,refs,public,public_worker,save,digest,prepare
from model.nano29 import separate

REPORT = refs.HERE/"nano29_followup.json"
RECOUNT = refs.HERE/"nano29_recount.json"
FIRST_SHA = "b89bbb746232f991da59c2015d7db80ae9dee73f90110b9b245ed4f3c868e6cb"
CHECK = refs.HERE/"nano29_comprehension.json"
VERDICTS = refs.CACHE/"repeat-verdicts.json"
KEY = transfer.KEY


def changes(original,updated):
    """The worker also asserts every token ID against the original next token."""
    changed = malformed = 0
    for a,b in zip(original,updated,strict=True):
        if a["id"]!=b["id"] or a["prompt_tokens"]!=b["prompt_tokens"]:
            raise ValueError("Unmatched instruction")
        if a["answer"]==b["answer"]:
            continue
        if (b["generation_tokens"]>a["generation_tokens"] or b["finish_reason"]!="stop"
                or not a["answer"].startswith(b["answer"])):
            raise ValueError("Unexpected rewrite")
        changed += 1
        malformed += int(not b["answer"].strip() or "\ufffd" in b["answer"])
    return dict(changed=changed,malformed=malformed)


def scores_by_model(scores):
    # The frozen scorer names its candidate slot after the initial experiment.
    # Remap that slot only. Answer records, model identities and hashes remain separate.
    if isinstance(scores,dict):
        return {KEY if k==trial.KEY else k:scores_by_model(v) for k,v in scores.items()}
    return scores


def reuse(items,previous,votes):
    if set(votes)!=set(previous) or any(type(v) is not bool for v in votes.values()):
        raise ValueError("Unmatched historical submission")
    by_signature = {}
    for k,item in previous.items():
        if by_signature.setdefault(public.digest(item),votes[k])!=votes[k]:
            raise ValueError("Conflicting prior verdicts")
    matched,pending = {},{}
    for k,item in items.items():
        sig = public.digest(item)
        if sig in by_signature:
            matched[k]=by_signature[sig]
        else:
            pending[k]=item
    return matched,pending


def combine(run,raw):
    if set(raw)!={"after","lengths","updated"} or raw["lengths"]!=run["lengths"]:
        raise ValueError("Changed or missing follow-up evidence")
    return dict(before=run["before"],original=run["original"],**raw)


def assess():
    # The first report was sealed before a console-only aggregation failure.
    # Recompute the entire result from the original responses and require parity.
    expected = json.loads(public_worker.verified(REPORT,FIRST_SHA))
    first_source = prepare.RUN/"initial-followup.py"
    paths = [Path(trial.__file__),repeat.PIN,trial.REPORT,repeat.original.PINS,separate.PIN]
    stamp = prepare.prior.prior.old.files(paths)
    stamp["evals/nano29_followup.py"] = digest(first_source)
    if stamp!=expected["identity"]["files"]:
        raise ValueError("Changed original evidence")
    record = json.loads(trial.REPORT.read_text())
    if trial.assess()!=record:
        raise ValueError("Changed first assessment or grader")
    tasks,arms,run = repeat.original.read()
    first = trial.submissions(tasks,arms)
    votes = json.loads(public_worker.verified(trial.VERDICTS,record["verdicts"]))["answers"]
    if trial.score(tasks,arms,run,votes)["scores"]!=record["scores"]:
        raise ValueError("Changed original scores")
    arm,raw = repeat.read()
    history = combine(run,raw)
    groups = {KEY:{}}
    refs.OLD.partition(groups,tasks,{KEY:arm},[KEY])
    edits = {k:changes(arms[BASE][k],v) for k,v in groups[KEY].items()}
    arms[trial.KEY] = groups[KEY]
    items = trial.submissions(tasks,arms)
    matched,pending = reuse(items,first,votes)
    identity = dict(files=stamp,items=public.digest(items))
    sha = expected["verdicts"]
    cache = json.loads(public_worker.verified(VERDICTS,sha))
    if cache["identity"]!=identity or set(cache["answers"])!=set(pending):
        raise ValueError("Unmatched isolated judgments")
    result = trial.score(tasks,arms,history,dict(matched,**cache["answers"]))
    result["scores"] = scores_by_model(result["scores"])
    result["checks"]["no_malformed_edits"] = all(not v["malformed"] for v in edits.values())
    if any(stamp[k]!=v for k,v in prepare.prior.prior.old.files(paths).items()):
        raise ValueError("Changed follow-up")
    report = dict(**result,edits=edits,identity=identity,verdicts=sha,reused=len(matched),
                  graded=len(pending),distinct=cache["distinct"])
    if expected!=report or digest(REPORT)!=FIRST_SHA:
        raise ValueError("Changed follow-up scores")
    audit = dict(source=digest(Path(__file__)),report=FIRST_SHA,verified=True)
    if not RECOUNT.exists():
        save(RECOUNT,audit)
    if json.loads(RECOUNT.read_text())!=audit:
        raise ValueError("Changed recount procedure")
    edits["public"] = {k:sum(edits[g][k] for g in trial.PUBLIC) for k in ("changed","malformed")}
    print(result["checks"],result["retention"])
    for name in ("public",*trial.NEW,*trial.OLD):
        print(name,result["scores"][name]["counts"],edits[name])


def comprehension():
    rows,arms = transfer.read()
    if (len({prepare.normal(r["prompt"]) for r in rows})!=80 or
            any(r.get("route")!="language" for k,v in arms.items() if k!=refs.QWEN for r in v)):
        raise ValueError("Unexpected route or repeated comprehension prompt")
    edits = changes(arms[BASE],arms[KEY])
    literal = {trial.KEY if k==KEY else k:trial.literal(rows,v) for k,v in arms.items()}
    scores = scores_by_model(trial.compare(rows,literal,paired=True))
    report = dict(files=prepare.prior.prior.old.files([Path(__file__),Path(trial.__file__),
                  transfer.PIN,transfer.PINS,separate.PIN]),edits=edits,scores=scores)
    if not CHECK.exists():
        save(CHECK,report)
    if json.loads(CHECK.read_text())!=report:
        raise ValueError("Changed comprehension assessment")
    print(scores["counts"],scores["complete"],scores["raw"],edits)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comprehension",action="store_true")
    args = parser.parse_args()
    if args.comprehension:
        comprehension()
    else:
        assess()
