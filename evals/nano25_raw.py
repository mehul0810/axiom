"""Matched public generation and separate teacher-forced Nano 2.5 retention."""
import argparse
import json
from pathlib import Path

from axiom_resources import Planner, model_session
from evals import holdout18_code, nano11_gate as gate, nano18_controls as runner, nano19
from evals import nano23_grades as scoring, nano24_raw as prior, nano24_retention as retention
from evals import nano25_controls as controls, nano25_raw_worker as worker, public, public_worker
from evals.nano12_controls import save
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano21 import apple
from model.nano25 import train

BASE, OLD, RAW = prior.BASE, prior.RAW, worker.RAW
ARMS = ("adapter","full","selected")
PINS = Path(__file__).with_name("nano25_raw_first.json")
REPORT = Path(__file__).with_suffix(".json")
FIRST = controls.CACHE/"raw-public.json"
HITS = controls.CACHE/"raw-retention.json"
VERDICTS = controls.CACHE/"raw-public-grades.json"


def checkpoints(fit):
    return dict(parent=(train.base.EXPORT/train.WEIGHTS,fit["identity"]["parent"]),
                selected=(train.FIT/train.WEIGHTS,fit["weights"]),
                **{arm:(train.FIT/(arm+".safetensors"),info["sha256"])
                   for arm,info in fit["arms"].items()})


def identity(groups,rows,fit):
    pins = json.loads(retention.PINS.read_text())
    raw = public.digest(rows)
    if (raw!=pins["identity"]["raw"] or sum(retention.raw.TOTALS.values())!=2176
            or fit["identity"]["parent"]!=json.loads(prior.PINS.read_text())["identity"]["parent"]):
        raise ValueError("Different retention data or retained generator")
    modules = (worker,apple,nano,prior,prior.collect,retention,retention.raw,retention.protection,
               retention.nano20_language,scoring,scoring.prior,gate,runner,public_worker)
    paths = [Path(m.__file__) for m in modules]
    paths += [Path(__file__),train.PIN,prior.PINS,prior.REPORT,retention.PINS]
    return dict(public=public.digest(groups),raw=raw,
                weights={k:sha for k,(_,sha) in checkpoints(fit).items()},
                files={str(p.relative_to(public_worker.ROOT)):digest(p) for p in paths})


def check_pins(stamp):
    pins = json.loads(public_worker.verified(PINS,stamp))
    for path,key in ((FIRST,"first"),(HITS,"hits")):
        if digest(path)!=pins[key]:
            raise ValueError("Raw records changed during grading")
    for name,sha in pins["identity"]["files"].items():
        if digest(public_worker.ROOT/name)!=sha:
            raise ValueError("Raw protocol changed during grading")


def measure(rows,fit):
    """No gold prefix is sent to the generation worker."""
    planner = Planner("eco")
    hits = {}
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        for arm,(path,sha) in checkpoints(fit).items():
            planner.before_load()
            net = apple.language(path,sha)
            hits[arm] = {k:sorted(retention.raw.measure(mx,net,v,planner)) for k,v in rows.items()}
            del net
    return hits


def retained(hits,original):
    if set(hits)!={"parent",*ARMS} or hits["parent"]!=original:
        raise ValueError("Missing arm or changed retained success IDs")
    result = {}
    for arm in ARMS:
        groups = retention.raw_results(dict(before=hits["parent"],after=hits[arm]))
        for k,group in groups.items():
            group["lost_ids"] = sorted(set(original[k])-set(hits[arm][k]))
        result[arm] = dict(groups=groups,**{k:sum(g[k] for g in groups.values())
                            for k in ("total","before","after","gains","losses")})
    return result


def validate(groups,run,sha):
    if (set(run)!={"model","weights","cases"} or run["model"]!=RAW or run["weights"]!=sha
            or any(type(r[k]) is not int for r in run["cases"]
                   for k in ("generation_tokens","prompt_tokens"))):
        raise ValueError("Invalid selected generator or token counts")
    # The 2.4 validator uses its own model label to enforce raw-only language routes.
    return prior.collect.validate(groups,dict(model=OLD,cases=run["cases"],proposals=[]),OLD)


def read(collect=False):
    if collect and any(p.exists() for p in (PINS,REPORT,VERDICTS)):
        raise FileExistsError("Raw first answers already frozen")
    fit = train.verify()
    groups,old = prior.read()
    rows = retention.raw.retention_rows(nano.Tokenizer())
    stamp = identity(groups,rows,fit)
    pins = dict(identity=stamp) if collect else json.loads(PINS.read_text())
    if pins["identity"]!=stamp:
        raise ValueError("Changed protocol or models")
    history = json.loads(retention.PINS.read_text())
    original = json.loads(public_worker.verified(retention.FIRST,history["first"]))["raw"]["before"]
    if collect:
        controls.CACHE.mkdir(mode=0o700,parents=True,exist_ok=True)
        if not FIRST.exists():
            cases = [c for group in groups.values() for c in group]
            run = runner.invoke(worker,cases,str(train.FIT/train.WEIGHTS),fit["weights"])
            save(FIRST,dict(identity=stamp,run=run))
        pins["first"] = digest(FIRST)
    record = json.loads(public_worker.verified(FIRST,pins["first"]))
    if record["identity"]!=stamp:
        raise ValueError("Changed first answers")
    actions = validate(groups,record["run"],fit["weights"])
    if collect:
        if not HITS.exists():
            save(HITS,dict(identity=stamp,hits=measure(rows,fit)))
        pins["hits"] = digest(HITS)
    raw = json.loads(public_worker.verified(HITS,pins["hits"]))
    scores = retained(raw["hits"],original)
    if raw["identity"]!=stamp or (collect and identity(groups,rows,train.verify())!=stamp):
        raise ValueError("Changed retention inputs")
    if collect:
        save(PINS,pins)
    return groups,old,actions,scores


def submissions(groups,actions,model):
    items = {}
    for name,cases in groups.items():
        for case,row in zip(cases,actions[name],strict=True):
            if case["suite"] in scoring.CODE:
                key = nano19.sandbox_key(name,model,case,row)
                if key in items:
                    raise ValueError("Duplicate public submission")
                items[key] = (name,case,row["answer"])
    if len(items)!=46:
        raise ValueError("Incomplete public submissions")
    return items


def verdicts(path,sha,items):
    grades = json.loads(public_worker.verified(path,sha))
    if set(grades)!=set(items) or any(type(v) is not bool for v in grades.values()):
        raise ValueError("Unexpected public grades")
    return grades


def compare(cases,parent,old,new):
    arms = parent,old,new
    for arm in arms:
        gate.recount(cases,arm,regrade=False)
    for rows in zip(*(a["cases"] for a in arms),strict=True):
        votes = {}
        for row in rows:
            if (row["prompt_tokens"]!=rows[0]["prompt_tokens"] or row["route"]!="language"
                    or votes.setdefault(row["answer"],row["passed"])!=row["passed"]):
                raise ValueError("Inconsistent raw comparison")
    result = dict(total=len(cases),counts={a["model"]:a["passed"] for a in arms},
                  suites={a["model"]:a["scores"] for a in arms})
    for key,arm in (("vs_parent",parent),("vs_24",old)):
        before,after = arm["cases"],new["cases"]
        lost = [a["id"] for a,b in zip(before,after,strict=True) if a["passed"] and not b["passed"]]
        result[key] = dict(lost_ids=lost,**scoring.prior.delta(before,after))
    return result


def assess(grade=False):
    if grade and (VERDICTS.exists() or REPORT.exists()):
        raise FileExistsError("Do not re-execute public submissions")
    stamp = digest(PINS)
    groups,old,actions,scores = read()
    previous = prior.assess()
    parents = prior.baseline(groups)
    saved = verdicts(prior.VERDICTS,previous["verdicts"],submissions(groups,old,OLD))
    items = submissions(groups,actions,RAW)
    if grade:
        check_pins(stamp)
        grades = {}
        for key,(name,case,answer) in items.items():
            grader = holdout18_code if name=="code" else public.SUITES[case["suite"]]
            grades[key] = grader.grade(case,answer)
        check_pins(stamp)
        if any(type(v) is not bool for v in grades.values()):
            raise ValueError("Invalid grades")
        save(VERDICTS,grades)
    sha = digest(VERDICTS) if grade else json.loads(REPORT.read_text())["verdicts"]
    grades = verdicts(VERDICTS,sha,items)
    result = dict(first=stamp,verdicts=sha,sandbox=len(grades),retention=scores)
    for name,cases in groups.items():
        prior_arm = scoring.score(name,cases,OLD,old[name],saved)
        selected = scoring.score(name,cases,RAW,actions[name],grades)
        result[name] = compare(cases,parents[name],prior_arm,selected)
        for field in ("counts","suites"):
            if {k:result[name][field][k] for k in (BASE,OLD)}!=previous[name][field]:
                raise ValueError("Changed public controls")
    result["public"] = {k:sum(result[n]["counts"][k] for n in groups) for k in (BASE,OLD,RAW)}
    check_pins(stamp)
    if saved or grades or digest(VERDICTS)!=sha or digest(prior.VERDICTS)!=previous["verdicts"]:
        raise ValueError("Unused or changed verdicts")
    if grade:
        save(REPORT,result)
    if result!=json.loads(REPORT.read_text()):
        raise ValueError("Changed raw scores")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",nargs="?",choices=("collect","grade","recount"),default="recount")
    action = parser.parse_args().action
    if action=="collect":
        read(collect=not PINS.exists())
    else:
        print(json.dumps(assess(grade=action=="grade")["public"],indent=2))
