"""Reconcile first responses and apply every predeclared Nano 3.2 acceptance requirement."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path

from evals import nano32_reading as reading, nano32_tasks as tasks, nano32_replay as history
from evals.nano12_controls import save
from evals.nano32_tasks import BASE, KEY, MODELS, STYLES
from model.nano11.sources import digest
from model.nano32 import prepare, runtime, train

PIN = Path(__file__).with_suffix(".json")
COLUMNS = ("public","reading","pairs","ranked","without",*STYLES,"both")
SIZES = dict(code30=24,reason30=24,route30=12,arithmetic30=12,
             code31=24,one31=12,two31=12,arithmetic31=24,code31_extra=24,
             familiar_operations=24,familiar_prompt=24,familiar_operations_extra=24,familiar_prompt_extra=24)


def sources(reader,exercises,past,model,inputs):
    return prepare.files([Path(__file__),prepare.PLAN,prepare.PIN,inputs.PLAN,inputs.PIN,model.PIN,
                          train.PIN if model is runtime else model.PIN,exercises.PIN,exercises.REPORT,
                          reader.FIRST,reader.REPORT,past.PIN,past.REPORT])


def transitions(before,after,total,delta):
    gain,loss = delta["gains"],delta["losses"]
    if (any(type(n) is not int or not 0<=n<=total for n in (before,after,gain,loss))
            or after-before!=gain-loss or gain>total-before or loss>before):
        raise ValueError("Inconsistent outcome transitions")


def reading_results(group,total,models):
    values = group["results"]
    if set(values)!=set(models) or any(v["total"]!=total for v in values.values()):
        raise ValueError("Incomplete reading comparison")
    for method in ("exact","ranked"):
        delta = group["changes"][method]
        for field,n,change in (("correct",total,delta),("both",total//2,delta["pairs"])):
            low,high = change["ci95_pp"]
            if not -100<=low<=high<=100:
                raise ValueError("Invalid paired interval")
            transitions(values[BASE][method][field],values[KEY][method][field],n,change)
    return values


def check_row(row,total):
    counts = row["counts"]
    if row["total"]!=total or any(type(n) is not int or not 0<=n<=total for n in counts.values()):
        raise ValueError("Incorrect size or count")
    transitions(counts[BASE],counts[KEY],total,row["raw"])
    return counts


def summary(words,exercises,past):
    if exercises["positive_controls"]!=48 or exercises["retention_controls"]!=168:
        raise ValueError("Missing controls")
    fresh = words["fresh"]
    values = reading_results(fresh,80,MODELS)
    paired = (BASE,KEY)
    reading_results(words["original_boundary"],80,paired)
    reading_results(words["retained"],328,paired)
    previous = {}
    for name,n,alternate in reading.HISTORY:
        for field in filter(None,(name,alternate)):
            group = words["history"][field]
            reading_results(group,n,paired)
            for method in ("exact","ranked"):
                previous[field+"_"+method] = group["changes"][method]["losses"]
    for method in ("exact","ranked"):
        for field in ("gains","losses"):
            count = sum(words["history"][name]["changes"][method][field] for name,_,_ in reading.HISTORY)
            if count!=words["retained"]["changes"][method][field]:
                raise ValueError("Combined retention transitions differ")
    styles = fresh["changes"]["style"]
    if len(styles)!=2:
        raise ValueError("Missing held-out style")
    for style,delta in styles.items():
        reading_results(dict(results={k:v["style"][style] for k,v in values.items()},changes=delta),40,MODELS)
    code = {name:check_row(exercises["scores"][name],24 if name!="code" else 48)
            for name in (*STYLES,"both","code")}
    if set(exercises["retention"])!=set(SIZES):
        raise ValueError("Missing exercise group")
    for name,n in SIZES.items():
        row = exercises["retention"][name]
        check_row(row,n)
        previous[name] = row["raw"]["losses"]
    public = check_row(past["scores"]["public"],143)
    rows = [past["scores"][name] for name in history.SETS]
    for row,n in zip(rows,(143,80,80,160,80,120,80),strict=True):
        check_row(row,n)
    repeated = {k:sum(row["counts"][k] for row in rows) for k in paired}
    repeated.update({k:sum(row["raw"][k] for row in rows) for k in ("gains","losses")})
    retained = past["retention"]
    prose = retained["prose"]
    if (retained["total"]!=2176 or prose["rows"]!=331 or prose["targets"]!=36217
            or any(not math.isfinite(prose[k]) or prose[k]<0 for k in ("before","after"))):
        raise ValueError("Unmatched retention controls")
    transitions(retained["before"],retained["after"],2176,retained)
    previous.update(generated=repeated["losses"],sequences=retained["losses"])
    matrix = {}
    for k in MODELS:
        r = values[k]
        a,b = [code[style][k] for style in STYLES]
        if (a+b!=code["code"][k] or not max(0,a+b-24)<=code["both"][k]<=min(a,b)
                or sum(v["exact"]["correct"] for v in r["style"].values())!=r["exact"]["correct"]):
            raise ValueError("Inconsistent style totals")
        line = (public[k],r["exact"]["correct"],r["exact"]["both"],r["ranked"]["correct"],
                r["no_passage"]["correct"],a,b,code["both"][k])
        matrix[k] = dict(zip(COLUMNS,line,strict=True))
    change = {k:matrix[KEY][k]-matrix[BASE][k] for k in COLUMNS}
    checks = dict(reading=change["reading"]>0 and fresh["changes"]["exact"]["ci95_pp"][0]>0,
                  complete_pairs=change["pairs"]>0,
                  reading_styles=all(v["exact"]["gains"]>=v["exact"]["losses"] for v in styles.values()),
                  coding=change["both"]>0,coding_styles=all(change[k]>=0 for k in STYLES),
                  no_losses=all(n==0 for n in previous.values()),prose=prose["after"]<=prose["before"])
    detail = {}
    for field in ("style","change"):
        for name,group in fresh["changes"][field].items():
            counts = {k:values[k][field][name]["exact"]["correct"] for k in paired}
            delta = group["exact"]
            transitions(counts[BASE],counts[KEY],40,delta)
            detail[name] = dict(counts=counts,interval=delta["ci95_pp"])
    return dict(matrix=matrix,repeated=repeated,lost=previous,checks=checks,eligible=all(checks.values()),
                reading=detail,exact=fresh["changes"]["exact"])


def load(path):
    return json.loads(path.read_text())



def read(seal=False,recount=False,confirmation=False):
    if confirmation:
        from evals import nano32_confirm_read as reader, nano32_confirm_tasks as exercises
        from evals import nano32_confirm_replay as past
        from model.nano32 import conservative as model, recovery_data as inputs
        pin = PIN.with_name("nano32_confirmation.json")
    else:
        reader,exercises,past,model,inputs,pin = reading,tasks,history,runtime,prepare,PIN
    key = exercises.KEY
    if seal and pin.exists():
        raise FileExistsError(pin)
    modules = reader,exercises,past,model,inputs
    stamp = sources(*modules)
    if seal or recount:
        with redirect_stdout(StringIO()):
            model.verify()
            inputs.training()
            reader.run()
            exercises.assess()
            past.assess()
    candidate = load(model.PIN)
    words, runs, replay = load(reader.REPORT),load(exercises.REPORT),load(past.REPORT)
    weights = candidate["weights"]
    if (runs["first"]!=digest(exercises.PIN) or words["first"]!=digest(reader.FIRST)
            or any(w!=weights for w in (words["models"][key]["weights"],
                    load(reader.FIRST)["models"][key]["weights"],
                    load(exercises.PIN)["identity"]["models"][key]["weights"],
                    load(past.PIN)["identity"]["model"]["weights"]))
            or sources(*modules)!=stamp):
        raise ValueError("Mismatched first responses or checkpoint")
    if confirmation:
        if (any(v["candidate"]!=key or v["score_key"]!=KEY for v in (runs,replay,words["identity"]))
                or runs["style_slots"]!=exercises.STYLE_SLOTS):
            raise ValueError("Mismatched confirmation mapping")
    elif load(train.PIN)["weights"]!=weights:
        raise ValueError("Mismatched initial fit")
    result = dict(files=stamp,candidate=key,weights=weights,**summary(words,runs,replay))
    if confirmation:
        def label(k):
            return key if k==KEY else k
        result["matrix"] = {label(k):{exercises.STYLE_SLOTS.get(field,field):n for field,n in row.items()}
                            for k,row in result["matrix"].items()}
        for item in result["reading"].values():
            item["counts"][key] = item["counts"].pop(KEY)
        result["repeated"][key] = result["repeated"].pop(KEY)
    if seal:
        save(pin,result)
    if load(pin)!=result:
        raise ValueError("Aggregate evidence changed")
    print("Local recount verified" if seal or recount else "Saved aggregate results")
    first,second = exercises.STYLES
    print(f"Model          Public/143  Reading/80  Pairs/40  Rank/80  No text/80  {first+'/24':>17} {second+'/24':>12}  Both/24")
    for k,row in result["matrix"].items():
        print(f"{k:<14}"+"".join(f"{n:>{w}}" for n,w in zip(row.values(),(11,12,10,9,12,19,13,9),strict=True)))
    for name,item in result["reading"].items():
        print(name,"/40",item["counts"],"95% paired interval (pp)",item["interval"])
    print("Exact reading change (pp)",result["exact"])
    print("Repeated including public /743",result["repeated"])
    print("Prior losses by check",{k:n for k,n in result["lost"].items() if n})
    print("Eligible for separate review" if result["eligible"] else "Keep existing models. Failed checks",
          ", ".join(k for k,v in result["checks"].items() if not v))
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--seal",action="store_true")
    action.add_argument("--recount",action="store_true")
    parser.add_argument("--confirmation",action="store_true",help="show the separate 3.2r study")
    read(**vars(parser.parse_args()))
