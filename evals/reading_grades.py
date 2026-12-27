"""Compare the selected arm with the protected standalone 2.9 on exactly the old tasks."""
import argparse
import json
from pathlib import Path

from evals import reading_replay as replay
from evals.reading_replay import prior,refs,public,public_worker,prepare,digest,save

trial = prior.trial
REPORT = Path(__file__).with_name("reading_regression.json")
VERDICTS = replay.RUN/"verdicts.json"


def sources():
    files = [Path(__file__),replay.PIN,Path(replay.__file__),prior.REPORT,trial.REPORT,
             Path(trial.__file__),prior.repeat.PIN,prior.transfer.PINS,
             prepare.ROOT/"src/axiom/tools/checks.py"]
    files.extend(Path(m.__file__) for m in (trial.grades,trial.execution,trial.grades.nano23_grades,
                 trial.grades.nano19,trial.grades.holdout18,trial.grades.holdout18_code,public,
                 trial.grades.gate,public_worker,*public.SUITES.values()))
    return prepare.prior.prior.old.files(files)


def matches(base,answers):
    if len(base)!=len(answers) or any(a["id"]!=b["id"] or a["prompt_tokens"]!=b["prompt_tokens"]
            or b["route"]!="language" for a,b in zip(base,answers,strict=True)):
        raise ValueError("Different input conditions")


def compare(rows,left,right):
    matches(left,right)
    a = trial.literal(rows,left)
    b = trial.literal(rows,right)
    return trial.compare(rows,{trial.BASE:a,trial.KEY:b},paired=True)


def collect_votes(items,stamp,grade,record):
    identity = dict(files=stamp,submissions=public.digest(items))
    if grade and not VERDICTS.exists():
        print("Grading matched submissions in isolation",len(items),flush=True)
        save(VERDICTS,dict(identity=identity,**trial.execution.verdicts(items)))
    sha = digest(VERDICTS) if grade else record["verdicts"]
    cache = json.loads(public_worker.verified(VERDICTS,sha))
    if (cache["identity"]!=identity or set(cache["answers"])!=set(items)
            or cache["distinct"]!=len({public.digest(v) for v in items.values()})
            or any(type(v) is not bool for v in cache["answers"].values())):
        raise ValueError("Changed isolated checks")
    return cache,sha


def public_questions(tasks,models,stamp,grade,record):
    items = {}
    for name in trial.PUBLIC:
        matches(*(arm[name] for arm in models.values()))
        for key,arm in models.items():
            for c,r in zip(tasks[name],arm[name],strict=True):
                if c["suite"] in trial.grades.nano19.CODE:
                    token = trial.grades.nano19.sandbox_key(name,key,c,r)
                    items[token] = name,c,r["answer"]
    if len(items)!=92:
        raise ValueError("Incomplete public submissions")
    cache,sha = collect_votes(items,stamp,grade,record)
    available = cache["answers"].copy()
    rows = []
    output = {k:[] for k in models}
    for name in trial.PUBLIC:
        rows.extend(tasks[name])
        for key,arm in models.items():
            result = trial.grades.nano23_grades.score(name,tasks[name],key,arm[name],available)
            trial.grades.gate.recount(tasks[name],result,regrade=False)
            output[key].extend(result["cases"])
    if available or len(rows)!=143:
        raise ValueError("Invalid public evaluation")
    scores = trial.compare(rows,output)
    scores["suites"] = {s:{k:sum(r["passed"] for r in v if r["suite"]==s)
                           for k,v in output.items()} for s in public.SUITES}
    return scores,sha,cache["distinct"]


def names(item,key):
    """The historical scorer uses fixed left and right slots."""
    if not isinstance(item,dict):
        return item
    slots = {trial.BASE:replay.study.KEY,trial.KEY:key}
    return {slots.get(k,k):names(v,key) for k,v in item.items()}


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if grade else json.loads(REPORT.read_text())
    stamp = sources()
    selected,answers,raw = replay.read()
    tasks,_ = prior.repeat.original.packets()
    previous,before = prior.repeat.read()
    base = {prior.KEY:{}}
    refs.OLD.partition(base,tasks,{prior.KEY:previous},[prior.KEY])
    baseline = base[prior.KEY]
    published = json.loads(public_worker.verified(prior.REPORT,prior.FIRST_SHA))
    if set(before)!={"after","lengths","updated"}:
        raise ValueError("Incomplete protected evidence")
    run = prior.combine(dict(before=before["after"],original=before["updated"],lengths=before["lengths"]),raw)
    history = trial.retention_summary(run,{k:len(v) for k,v in refs.OLD.raw_rows().items()})
    if (history["before"]!=published["retention"]["after"]
            or history["prose"]["before"]!=published["retention"]["prose"]["after"]):
        raise ValueError("Historical sequence baseline changed")
    models = {trial.BASE:baseline,trial.KEY:answers}
    summary,sha,distinct = public_questions(tasks,models,stamp,grade,expected)
    results = {name:compare(tasks[name],baseline[name],answers[name]) for name in (*trial.NEW,*trial.OLD)}
    results["public"] = summary
    for name,result in results.items():
        if published["scores"][name]["counts"][prior.KEY]!=result["counts"][trial.BASE]:
            raise ValueError("Historical score changed")
    if any(v[trial.BASE]!=published["scores"]["categories"][k]["counts"][prior.KEY]
           for k,v in summary["suites"].items()):
        raise ValueError("Public category changed")
    rows,control = prior.transfer.read()
    results["transfer"] = compare(rows,control[prior.KEY],answers["transfer"])
    if results["transfer"]["counts"][trial.BASE]!=json.loads(prior.CHECK.read_text())["scores"]["counts"][prior.KEY]:
        raise ValueError("Different transfer result")
    if stamp!=sources():
        raise ValueError("Changed grading sources")
    result = dict(selected=selected,files=stamp,verdicts=sha,distinct=distinct,history=history,
                  scores=names(results,selected))
    if grade:
        save(REPORT,result)
    if json.loads(REPORT.read_text())!=result:
        raise ValueError("Recount failed")
    for k,v in results.items():
        print(k,list(v["counts"].values()),v["raw"]["gains"],v["raw"]["losses"])
    print("Retention",history["after"],history["gains"],history["losses"])
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grade",action="store_true",help="execute public code once via the isolated graders")
    assess(parser.parse_args().grade)
