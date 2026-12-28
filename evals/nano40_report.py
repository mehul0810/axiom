"""Offline comparison against the same 3.9 and peer evidence."""
from pathlib import Path
from evals.nano40 import SIZES, HERE, prepare, read, digest, prior


def verify_fit(size,fit,reference):
    if fit["parameters"]!=SIZES[size] or any(fit[k]!=reference[k] for k in
            ("order","steps","targets","answer_targets")):
        raise ValueError("Unmatched training")
    if fit["identity"]["parent"]!=read(prior.REPORT)["weights"]:
        raise ValueError("Unmatched parent")
    for file,sha in fit["identity"]["files"].items():
        if digest(prepare.ROOT/file)!=sha:
            raise ValueError("Changed source "+file)


def validate(row,total):
    ids = row["lost"]
    if (row["total"]!=total or len(set(ids))!=len(ids)
            or any(type(i)!=int or not 0<=i<total for i in ids)
            or not 0<=len(ids)<=row["before"]<=total
            or not 0<=row["gains"]<=total-row["before"]
            or row["after"]!=row["before"]+row["gains"]-len(ids)):
        raise ValueError("Invalid transitions")
    return len(ids)


def check_development(fit,changes):
    for key,row in changes["base"].items():
        if any(row[k]!=fit[k][key] for k in ("before","after")):
            raise ValueError("Different base development answers")
    for key,row in read(prior.REPORT)["integrated"].items():
        if changes["integrated"][key]["before"]!=row["after"]:
            raise ValueError("Different integrated baseline")


def report():
    ref = read(prepare.HERE/"fit.json")["arms"]["full"]
    baseline = read(prior.OUTPUT)
    if baseline["controls"]!=prior.nano38_report.verified()["matrix"]:
        raise ValueError("Different peers")
    previous = read(Path(__file__).with_name("nano39_code.json"))
    print("model public reading reasoning Python both")
    for key,row in baseline["controls"].items():
        if not key.startswith("nano"):
            print(key,row["public"],row["reading"],row["reasoning"],row["email"]+row["specification"],row["coding"])
    identity = None
    for size in ("39",*SIZES):
        if size=="39":
            run = baseline
            programs = previous
        else:
            path = HERE/(size+".json")
            fit = read(path)
            verify_fit(size,fit,ref)
            if identity and identity!=fit["identity"]:
                raise ValueError("Unmatched arms")
            identity = fit["identity"]
            run,dev = [read(Path(__file__).with_name("nano40_"+tag+size+".json"))
                       for tag in ("","retention_")]
            for packet in (run,dev):
                if packet["fit"]!=digest(path) or packet["identity"]!=dict(
                        weights=fit["weights"],parent=identity["parent"]):
                    raise ValueError("Wrong checkpoint")
            programs = run["programs"]
            check_development(fit,dev["changes"])
            losses = [validate(dev["changes"][mode][key],n)
                      for mode in ("base","integrated")
                      for key,n in dict(article=128,tasks=282,guard=864).items()]
            for key,n in dict(public=143,reading=80,code=48).items():
                losses.append(validate(run["changes"][key],n))
            if dev["changes"]["base"]["guard"]["lost"]!=fit["lost"]:
                raise ValueError("Guard mismatch")
            for key,totals in {
                "public": (sum(baseline["scores"].values()),sum(run["scores"].values())),
                "reading": (sum(baseline["skills"].values()),sum(run["skills"].values())),
                "code": tuple(v["email"]+v["specification"] for v in (previous,programs))
            }.items():
                row = run["changes"][key]
                if (row["before"],row["after"])!=totals:
                    raise ValueError("Inconsistent replay totals")
            if not max(0,programs["email"]+programs["specification"]-24)<=programs["both"]<=min(programs["email"],programs["specification"]):
                raise ValueError("Impossible Python pairs")
            print("Retention veto",any(losses),"loss counts",losses)
        scores = run["skills"]
        print("3.9" if size=="39" else size+"M",sum(run["scores"].values()),
              sum(scores.values()),sum(scores.values())-scores["literal"],
              programs["email"]+programs["specification"],programs["both"])


if __name__=="__main__":
    report()
