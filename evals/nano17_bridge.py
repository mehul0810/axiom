"""Recovery evaluation. Preserve fresh first responses and replay only pinned deferrals."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from evals import fresh17,nano11_gate,nano12,nano13,nano15,nano17,nano17_retention
from evals import nano17_bridge_controls as controls,nano17_bridge_worker as worker,public,public_worker
from evals.nano12_controls import prompts,protocol,save
from model.nano11.sources import digest

RESULTS = Path(__file__).with_name("nano17_bridge_results.json")
FAMILIAR = RESULTS.with_name("nano17_bridge_familiar.json")
FRESH = "fresh17"


def output(name):
    return public.CACHE/f"nano17-bridge-{name}.json"


def earlier(name,cases):
    if name==FRESH:
        pins = json.loads(controls.PINS.read_text())
        raw = json.loads(public_worker.verified(controls.DIRECTORY/"trial.json",pins.pop("trial")))
        models = nano17.load_controls(cases,pins,controls.DIRECTORY)
        if raw["packet"]!=protocol(cases):
            raise ValueError("Wrong trial protocol")
        pin = nano17.worker.checked()
        for arm,key,mode in zip(raw["arms"],nano17.worker.KEYS,("fixed","adaptive"),strict=True):
            if (arm["model"]!=key or arm["provenance"]!=pin
                    or arm["mode"]!=mode or arm["mlx"]!=pin["mlx"]):
                raise ValueError("Different 1.7 trial")
            nano12.grades(cases,arm,False)
            models.append(arm)
        for model in models:
            nano11_gate.recount(cases,model,regrade=True)
        return models
    pins = json.loads(nano17.RESULTS.read_text())
    data = json.loads(public_worker.verified(nano17.output(name),pins[name]))
    nano17.check(name,cases,data,nano17.worker.checked())
    return data["models"]


def collect(name,cases):
    path = output(name).with_suffix(".raw.json")
    if not path.exists():
        args = [sys.executable,"-IB",worker.__file__]
        if name==FRESH:
            args.append("--full")
        print("Collecting",name,len(cases),flush=True)
        child = subprocess.run(args,text=True,input=json.dumps(prompts(cases)),
                               stdout=subprocess.PIPE,timeout=1800,check=True)
        save(path,dict(packet=protocol(cases),arms=json.loads(child.stdout)))


def score(name,cases,*,audit=False):
    raw = json.loads(output(name).with_suffix(".raw.json").read_text())
    if raw["packet"]!=protocol(cases):
        raise ValueError("Changed prompts")
    models = earlier(name,cases)
    pin = worker.checked()
    for mode,key,arm,old in zip(("fixed","adaptive"),worker.KEYS,raw["arms"],models[-2:],strict=True):
        if arm["model"]!=key or arm["mode"]!=mode or arm["provenance"]!=pin or arm["mlx"]!=pin["mlx"]:
            raise ValueError("Wrong recovery candidate")
        for row,parent in zip(arm["cases"],old["cases"],strict=True):
            if (row["id"]!=parent["id"] or row["prompt_tokens"]!=parent["prompt_tokens"]
                    or type(row["action"]) is not bool):
                raise ValueError("Wrong fallback input")
            if row["action"]:
                if parent["action"]:
                    raise ValueError("Replaced an existing structured decision")
                continue
            keys = ("answer","generation_tokens","finish_reason")
            if name==FRESH:
                if any(row[k]!=parent[k] for k in keys):
                    raise ValueError("Live fallback and control disagree")
            else:
                if set(row)!={"id","action","prompt_tokens"}:
                    raise ValueError("Unexpected cached response")
                row.update({k:parent[k] for k in keys})
        if name=="expanded" and audit:
            # Never re-execute a submission in an offline recount. Recover
            # only grades from the pinned report and check the first text below.
            pins = json.loads(RESULTS.read_text())
            previous = json.loads(public_worker.verified(output(name),pins[name]))
            scored = next(m for m in previous["models"] if m["model"]==key)
            for row,original in zip(arm["cases"],scored["cases"],strict=True):
                row.update({k:original[k] for k in ("passed","suite","prompt_sha256")})
            arm.update(scores=scored["scores"],passed=scored["passed"])
        else:
            nano12.grades(cases,arm,name=="expanded")
        nano11_gate.recount(cases,arm,regrade=name!="expanded")
    report = dict(**protocol(cases),suite=name,models=models+raw["arms"])
    if audit:
        pins = json.loads(RESULTS.read_text())
        if report!=json.loads(public_worker.verified(output(name),pins[name])):
            raise ValueError("Different first answers or grades")
    else:
        save(output(name),report)
    return report["models"]


def paired(rows):
    return sum(c["passed"] for c in nano13.pairs(rows))


def detail(models):
    result = {}
    for arm in models:
        rows = arm["cases"]
        breakdown = {}
        for suite in arm["scores"]:
            category = [r for r in rows if r["suite"]==suite]
            breakdown[suite] = dict(correct=sum(r["passed"] for r in category),pairs=paired(category))
        result[arm["model"]] = dict(total=arm["passed"],pairs=paired(rows),categories=breakdown)
    return result


def assessment():
    pins = json.loads(RESULTS.read_text())
    if set(pins)!={FRESH,"familiar",*nano17.PACKETS}:
        raise ValueError("Missing report")
    familiar = nano17.familiar(json.loads(public_worker.verified(FAMILIAR,pins["familiar"])),
                               worker.checked(),worker.KEYS)
    results = {}
    history = {key:Counter() for key in worker.KEYS}
    for name,packet in {FRESH:fresh17.cases,**nano17.PACKETS}.items():
        cases = packet()
        models = score(name,cases,audit=True)
        rows = [m["cases"] for m in models]
        union = [any(r["passed"] for r in group) for group in zip(*rows[-8:-4],strict=True)]
        item = results[name] = {"counts":{m["model"]:m["passed"] for m in models}}
        if name in (FRESH,"blind17","blind14"):
            item["breakdown"] = detail(models)
        for arm,trial in zip(models[-2:],models[-4:-2],strict=True):
            key = arm["model"]
            new = arm["cases"]
            delta = item[key] = nano11_gate.paired(rows[-5],new)
            delta.update(total=len(new),correct=arm["passed"],union=sum(union),
                         retained=sum(u and r["passed"] for u,r in zip(union,new,strict=True)),
                         trial_losses=nano11_gate.paired(trial["cases"],new)["losses"],
                         actions=sum(r["action"] for r in new))
            if name==FRESH:
                delta["pairs"] = nano11_gate.paired(nano13.pairs(rows[-5]),nano13.pairs(new))
                def filtered(group):
                    return [r for r in group if r["id"] not in {
                        "fresh17-reading-25","fresh17-reading-26","fresh17-state-05","fresh17-state-06"}]
                before,after = filtered(rows[-5]),filtered(new)
                if len(after)!=156:
                    raise ValueError("Invalid sensitivity subset")
                delta["sensitivity"] = nano11_gate.paired(nano13.pairs(before),nano13.pairs(after))
            else:
                history[key].update({k:v for k,v in delta.items() if isinstance(v,int)})
        item["adaptive"] = nano11_gate.paired(*rows[-2:])
        if name==FRESH:
            item["adaptive_pairs"] = nano11_gate.paired(*(nano13.pairs(r) for r in rows[-2:]))
    for key,t in history.items():
        if t["total"]!=2086:
            raise ValueError("Incomplete recovery history")
        fresh = results[FRESH][key]
        t["eligible"] = nano15.eligible(fresh,fresh["pairs"],t["losses"]+familiar[key]["losses"])
        t["scale"] = bool(t["eligible"] and t["retained"]==t["union"] and fresh["correct"]>=48
                          and results["blind14"][key]["correct"]>=120 and results["expanded"][key]["correct"]>=7)
    return dict(results=results,history=history,familiar=familiar)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("run","retention","assess"))
    stage = parser.parse_args().stage
    if stage=="run":
        for name,packet in {FRESH:fresh17.cases,**nano17.PACKETS}.items():
            if not output(name).exists():
                cases = packet()
                collect(name,cases)
                models = score(name,cases)
                print(name, [m["passed"] for m in models[-5:]],digest(output(name)),flush=True)
    elif stage=="retention":
        nano17_retention.main(worker,worker.runtime,bridge=True)
    else:
        print(json.dumps(assessment(),indent=2))
