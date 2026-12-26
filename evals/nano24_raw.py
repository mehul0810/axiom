"""Secondary public diagnostic for the two standalone Nano generators."""
import argparse
import json
from pathlib import Path

from evals import holdout18_code, nano11_gate as gate, nano18_controls as runner
from evals import nano19, nano21, nano23_grades as previous, nano24_collect as collect
from evals import nano24_controls as controls, nano24_worker as worker, public, public_worker
from evals.nano12_controls import protocol, save
from model.nano11.sources import digest
from model.nano24 import runtime

HERE = Path(__file__).parent
PINS = HERE/"nano24_raw_first.json"
REPORT = HERE/"nano24_raw.json"
FIRST = controls.CACHE/"raw-public.json"
VERDICTS = controls.CACHE/"raw-public-grades.json"
SIZES = dict(holdout=57,code=16,expanded=70)
BASE, RAW = controls.RAW, worker.RAW


def packets():
    all_groups = collect.packets()
    groups = {name:all_groups[name] for name in SIZES}
    if {k:len(v) for k,v in groups.items()}!=SIZES:
        raise ValueError("Incomplete public diagnostic")
    return groups


def identity(groups):
    runtime.verify()
    parent = runtime.previous.verify()
    source = nano21.worker.checked()
    nano21.validate_sources(source)
    if source["weights"]!=parent["identity"]["parent"]:
        raise ValueError("Different raw generator behind 2.3")
    primary = json.loads(collect.PINS.read_text())["identity"]
    for name,cases in groups.items():
        if primary["groups"][name]!=dict(tasks=public.digest(cases),protocol=protocol(cases)):
            raise ValueError("Public requests or grading criteria changed")
    paths = [Path(m.__file__) for m in (worker,collect,previous,runner,nano21,nano19,
                                         nano21.trial,public,holdout18_code,previous.holdout18)]
    paths.extend([Path(__file__),collect.PINS,runtime.PIN,runtime.previous.PIN,
                  nano21.collect.PINS,nano21.collect.ROUTES,nano21.RESULTS,nano21.CODE_PIN])
    paths.extend(Path(public.SUITES[c["suite"]].__file__) for c in groups["expanded"])
    files = {str(p.relative_to(public_worker.ROOT)):digest(p) for p in set(paths)}
    for key in (Path(worker.__file__),runtime.PIN,Path(collect.__file__)):
        path = str(key.relative_to(public_worker.ROOT))
        if files[path]!=primary["files"][path]:
            raise ValueError("Different generator or worker from the main run")
    return dict(files=files,parent=source["weights"],groups=public.digest(groups))


def read(collect_once=False):
    groups = packets()
    stamp = identity(groups)
    if collect_once and not FIRST.exists():
        cases = [c for rows in groups.values() for c in rows]
        run = runner.invoke(worker,cases,"raw")
        save(FIRST,dict(identity=stamp,run=run))
    pins = dict(identity=stamp,sha256=digest(FIRST)) if collect_once else json.loads(PINS.read_text())
    record = json.loads(public_worker.verified(FIRST,pins["sha256"]))
    actions = collect.validate(groups,record["run"],RAW)
    if record["identity"]!=stamp or pins["identity"]!=stamp or identity(packets())!=stamp:
        raise ValueError("Raw first answers or sources changed")
    if collect_once:
        save(PINS,pins)
    return groups,actions


def baseline(groups):
    pin = nano21.worker.checked()
    prior = json.loads(nano21.RESULTS.read_text())
    grades = nano21.prior_grades(nano21)
    result = {}
    for name,cases in groups.items():
        arm, = [a for a in nano21.inputs(name,cases,pin) if a["model"]==nano21.worker.BASE]
        nano21.score(name,cases,arm,grades)
        gate.recount(cases,arm,regrade=False)
        if (arm["passed"]!=prior[name]["counts"][arm["model"]]
                or arm["scores"]!=prior[name]["suites"][arm["model"]]):
            raise ValueError("Changed original raw public score")
        result[name] = dict(arm,model=BASE)
    return result


def submissions(groups,actions):
    for name,cases in groups.items():
        for case,row in zip(cases,actions[name],strict=True):
            if case["suite"] in previous.CODE:
                yield nano19.sandbox_key(name,RAW,case,row),name,case,row


def assess(grade=False):
    stamp = digest(PINS)
    groups,actions = read()
    before = baseline(groups)
    items = list(submissions(groups,actions))
    keys = {item[0] for item in items}
    if len(keys)!=46 or len(items)!=46:
        raise ValueError("Missing or duplicate public code submission")
    if grade:
        if REPORT.exists() or VERDICTS.exists():
            raise FileExistsError("Do not re-execute public submissions")
        verdicts = {}
        for key,name,case,row in items:
            grader = holdout18_code if name=="code" else public.SUITES[case["suite"]]
            verdicts[key] = grader.grade(case,row["answer"])
        if digest(PINS)!=stamp or any(type(v) is not bool for v in verdicts.values()):
            raise ValueError("Invalid public verdict or changed first answers")
        save(VERDICTS,verdicts)
    sha = digest(VERDICTS) if grade else json.loads(REPORT.read_text())["verdicts"]
    grades = json.loads(public_worker.verified(VERDICTS,sha))
    if set(grades)!=keys or any(type(v) is not bool for v in grades.values()):
        raise ValueError("Unexpected raw public grades")
    result = dict(first=stamp,verdicts=sha,sandbox=len(grades))
    for name,cases in groups.items():
        old = before[name]
        new = previous.score(name,cases,RAW,actions[name],grades)
        gate.recount(cases,new,regrade=False)
        for a,b in zip(old["cases"],new["cases"],strict=True):
            if (a["prompt_tokens"]!=b["prompt_tokens"] or a["route"]!="language"
                    or a["answer"]==b["answer"] and a["passed"]!=b["passed"]):
                raise ValueError("Inconsistent raw comparison")
        result[name] = dict(total=len(cases),counts={a["model"]:a["passed"] for a in (old,new)},
                            suites={a["model"]:a["scores"] for a in (old,new)},
                            vs_parent=previous.prior.delta(old["cases"],new["cases"]))
    result["public"] = {k:sum(result[name]["counts"][k] for name in groups) for k in (BASE,RAW)}
    if grades or digest(PINS)!=stamp or identity(groups)!=json.loads(PINS.read_text())["identity"]:
        raise ValueError("Changed sources or unused grades")
    if grade:
        save(REPORT,result)
    if result!=json.loads(REPORT.read_text()):
        raise ValueError("Raw public scores changed")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",nargs="?",choices=("collect","grade","recount"),default="recount")
    action = parser.parse_args().action
    if action=="collect":
        read(collect_once=not PINS.exists())
    else:
        print(json.dumps(assess(grade=action=="grade")["public"],indent=2))
