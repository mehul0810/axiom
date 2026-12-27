"""Compare the sealed Nano 3.1 first responses. The default needs no private data."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path

from evals import nano31_reading as reading, nano31_tasks as tasks, nano31_replay as history
from evals.nano12_controls import save
from evals.nano31_tasks import BASE, KEY, MODELS
from model.nano11.sources import digest
from model.nano31 import prepare, runtime, train

PIN = Path(__file__).with_suffix(".json")
GROUPS = ("previous","previous_original","retention")
COLUMNS = ("public","independent","pairs","structured","python","one","two")


def sources():
    return prepare.files([Path(__file__),prepare.PLAN,prepare.PIN,train.PIN,runtime.PIN,
                          tasks.PIN,tasks.REPORT,reading.FIRST,reading.REPORT,history.PIN,history.REPORT])


def reading_results(group, total):
    values = group["results"]
    if (any(v["total"]!=total for v in values.values()) or
            any(values[KEY][method]["correct"]-values[BASE][method]["correct"]
                != delta["gains"]-delta["losses"] for method,delta in group["changes"].items())):
        raise ValueError("Reading comparison does not reconcile")
    return values


def check_row(row, total):
    a,b = (row["counts"][k] for k in (BASE,KEY))
    if (row["total"]!=total or any(type(n) is not int or not 0<=n<=total for n in row["counts"].values())
            or b-a!=row["raw"]["gains"]-row["raw"]["losses"]):
        raise ValueError("Unmatched size or transitions")
    return row["counts"]


def summary(words, exercises, past):
    if exercises["positive_controls"]!=24 or exercises["retention_controls"]!=24:
        raise ValueError("Missing controls")
    independent = reading_results(words["fresh"],80)
    controlled = reading_results(words["structured"],48)
    previous = {}
    for k in GROUPS:
        reading_results(words[k],120 if k=="retention" else 80)
        for method in ("exact","ranked"):
            previous[k+"_"+method] = words[k]["changes"][method]["losses"]
    scores = exercises["scores"]
    runs = {name:check_row(scores[name],n) for name,n in
            (("code",24),("one",12),("two",12),("arithmetic",24))}
    for k in ("code","reason"):
        check_row(exercises["retention"][k],24)
        previous[k] = exercises["retention"][k]["raw"]["losses"]
    public = check_row(past["scores"]["public"],143)
    rows = [past["scores"][name] for name in history.SETS]
    for r,n in zip(rows,(143,80,80,160,80,120,80),strict=True):
        check_row(r,n)
    repeated = {k:sum(r["counts"][k] for r in rows) for k in (BASE,KEY)}
    repeated.update({k:sum(r["raw"][k] for r in rows) for k in ("gains","losses")})
    retained = past["retention"]
    prose = retained["prose"]
    if (retained["total"]!=2176 or prose["rows"]!=331 or prose["targets"]!=36217
            or retained["after"]-retained["before"]!=retained["gains"]-retained["losses"]):
        raise ValueError("Unmatched retention controls")
    previous.update(generated=repeated["losses"],sequences=retained["losses"])
    matrix = {}
    for k in MODELS:
        fresh = independent[k]["exact"]
        if runs["one"][k]+runs["two"][k]!=runs["arithmetic"][k]:
            raise ValueError("Arithmetic subtotals do not reconcile")
        matrix[k] = dict(zip(COLUMNS,(public[k],fresh["correct"],fresh["both"],
                                 controlled[k]["exact"]["correct"],runs["code"][k],
                                 runs["one"][k],runs["two"][k]),strict=True))
    gains = {k:matrix[KEY][k]-matrix[BASE][k] for k in COLUMNS}
    checks = dict(reading=gains["independent"]>0 and words["fresh"]["changes"]["exact"]["ci95_pp"][0]>0,
                  complete_pairs=gains["pairs"]>0, coding=gains["python"]>0,
                  arithmetic=gains["one"]+gains["two"]>0, two_step=gains["two"]>0,
                  no_losses=all(n==0 for n in previous.values()),prose=prose["after"]<=prose["before"])
    return dict(matrix=matrix,repeated=repeated,lost=previous,checks=checks,eligible=all(checks.values()))


def load(path):
    return json.loads(path.read_text())


def read(seal=False,recount=False):
    if seal and PIN.exists():
        raise FileExistsError(PIN)
    stamp = sources()
    if seal or recount:
        with redirect_stdout(StringIO()):
            runtime.verify()
            prepare.training()
            reading.run()
            tasks.assess()
            history.assess()
    candidate, fit = load(runtime.PIN), load(train.PIN)
    words, exercises, past = load(reading.REPORT), load(tasks.REPORT), load(history.REPORT)
    weights = candidate["weights"]
    if (exercises["first"]!=digest(tasks.PIN) or words["first"]!=digest(reading.FIRST)
            or any(w!=weights for w in (fit["weights"],words["models"][KEY]["weights"],
                    load(reading.FIRST)["models"][KEY]["weights"],
                    load(tasks.PIN)["identity"]["models"][KEY]["weights"],
                    load(history.PIN)["identity"]["model"]["weights"]))
            or sources()!=stamp):
        raise ValueError("Mismatched first responses or checkpoint")
    result = dict(files=stamp,weights=weights,**summary(words,exercises,past))
    if seal:
        save(PIN,result)
    if load(PIN)!=result:
        raise ValueError("Aggregate evidence changed")
    print("Local recount verified" if seal or recount else "Saved aggregate results")
    print("Model          Public/143  Reading/80  Pairs/40  Structured/48  Code/24  One/12  Two/12")
    for k,row in result["matrix"].items():
        print(f"{k:<14}"+"".join(f"{n:>{w}}" for n,w in zip(row.values(),(11,12,10,15,9,8,8),strict=True)))
    print("Repeated including public /743",result["repeated"])
    print("Prior successes lost by check",result["lost"])
    print("Eligible for separate review" if result["eligible"] else "Keep existing models. Failed checks",
          ", ".join(k for k,v in result["checks"].items() if not v))
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--seal",action="store_true")
    action.add_argument("--recount",action="store_true")
    read(**vars(parser.parse_args()))
