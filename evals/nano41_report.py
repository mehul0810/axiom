"""Offline validation of transition counts, frozen references and retention decisions."""
import argparse
from pathlib import Path
from evals import nano41 as run
from model.nano41.train import dataset, chunks, learning, ROOT, digest, read, train, REPORT, PIN


def local(fit):
    rows = dataset()
    for i,(order,stage) in enumerate(zip(chunks(rows),fit["stages"],strict=True)):
        if (read(ROOT/f"stage-{i}.json")!=dict(identity=fit["identity"],record=stage)
                or train.public.digest(order)!=stage["order"] or len(order)!=stage["steps"]):
            raise ValueError("Unmatched stage")
        counts = [learning.batch(rows,w,idx)[2:] for w,idx in order]
        if tuple(map(sum,zip(*counts)))!=(stage["targets"],stage["answers"]):
            raise ValueError("Unmatched token budget")
        if stage["fraction"] and digest(ROOT/f"stage-{i}.safetensors")!=stage["weights"]:
            raise ValueError("Changed retained stage")
    if run.Pilot().verify()!=read(run.FIRST)["model"]:
        raise ValueError("Unmatched inference checkpoint")
    for label,sha in read(run.FIRST)["answers"].items():
        if digest(ROOT/(label+".json"))!=sha:
            raise ValueError("Changed first response")


def metrics(arm):
    c = arm["programs"]
    code = c["email"]+c["specification"]
    if not max(0,code-24)<=c["both"]<=min(c["email"],c["specification"])<=24:
        raise ValueError("Impossible Python pairs")
    reading = sum(arm["skills"].values())
    return dict(public=sum(arm["scores"].values()),reading=reading,code=code,
                reasoning=reading-arm["skills"]["literal"],both=c["both"])


def verify_categories(before,after,delta,limits):
    for row in (before,after):
        if set(row)!=set(limits) or any(type(v)!=int or not 0<=v<=limits[k] for k,v in row.items()):
            raise ValueError("Invalid category counts")
    changes = [after[k]-before[k] for k in limits]
    if (sum(max(0,n) for n in changes)>delta["gains"]
            or sum(max(0,-n) for n in changes)>len(delta["lost"])):
        raise ValueError("Category change contradicts individual transitions")


def report(recount=False):
    fit = read(REPORT)
    run.validate(fit)
    first,record = read(run.FIRST),read(run.OUTPUT)
    if record["first"]!=digest(run.FIRST) or first["model"]["weights"]!=fit["weights"]:
        raise ValueError("Comparison mismatch")
    for resource in (fit["identity"],read(PIN),first):
        for name,sha in resource["files"].items():
            if digest(run.p.ROOT/name)!=sha:
                raise ValueError(name)
    if recount:
        local(fit)
    controls = run.replay.prior.nano38_report.verified()["matrix"]
    baseline = read(run.CONTROL)
    old,new = metrics(baseline),metrics(record)
    verify_categories(baseline["scores"],record["scores"],record["changes"]["public"],
                      dict(repoqa=25,ifeval=26,bfcl=20,gsm8k=26,humanevalplus=18,mbppplus=18,polyglot=10))
    verify_categories(baseline["skills"],record["skills"],record["changes"]["reading"],
                      dict(literal=20,relation=20,temporal=20,inference=20))
    def prompts(row):
        return {k:v for k,v in row["programs"].items() if k!="both"}
    verify_categories(prompts(baseline),prompts(record),record["changes"]["code"],
                      dict(specification=24,email=24))
    verify_categories({"both":old["both"]},{"both":new["both"]},record["changes"]["code"],{"both":24})
    for label,n in (("public",143),("reading",80),("code",48)):
        delta = record["changes"][label]
        run.nano40_report.validate(delta,n)
        if (delta["before"],delta["after"])!=(old[label],new[label]):
            raise ValueError("Unmatched grade totals")
    print("4.0",old,"4.1",new)
    for key,v in controls.items():
        if not key.startswith("nano"):
            print(key,v["public"],v["reading"],v["email"]+v["specification"],v["reasoning"],v["coding"])
    eligible = new["public"]>old["public"] and not any(r["lost"] for r in record["changes"].values())
    print("Proceed to independent testing",eligible)
    return eligible


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recount",action="store_true")
    report(**vars(parser.parse_args()))
