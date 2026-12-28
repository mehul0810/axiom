"""Audit immutable local inputs and compare individual successes."""
import re
from evals.nano45_retention import run,OUT
from evals.nano40_report import validate
from model.nano45.fit import WEIGHTS
from evals import nano45_retention
from model.nano45 import select
from pathlib import Path


def report():
    study,retention = run.read(run.OUT),run.read(OUT)
    fit,seal = run.read(run.FIT),run.read(run.SEAL)
    if (run.digest(Path(nano45_retention.__file__))!=retention["source"]
            or run.digest(Path(select.__file__))!=retention["route"]
            or run.digest(run.OUT)!=retention["first"] or run.digest(run.FIT)!=study["fit"]
            or run.digest(WEIGHTS)!=fit["weights"] or run.digest(run.SEAL)!=fit["seal"]
            or run.identity(run.lessons())!=seal["identity"] or run.digest(run.BLIND)!=seal["blind"]):
        raise ValueError("Changed study")
    rows = run.read(run.BLIND)
    for label,sha in dict(**study["packets"],bare=retention["bare_sha"],
                          reading45=retention["reading_sha"],code45=retention["code_sha"]).items():
        if run.digest(run.ROOT/(label+".json"))!=sha:
            raise ValueError(label)
    def replies(name):
        return run.read(run.ROOT/(name+".json"))["answers"]
    for name,expected in (("bare",retention["bare"]),("blind42",study["blind"]["42"]),
                          ("blind45",study["blind"]["direct"])):
        a = replies(name)
        if run.summarize(rows,a)!=expected:
            raise ValueError(name)
        numbers = sum(bool(re.fullmatch(r"[+-]?\d+",v.strip())) for v in a)
        unknown = sum(v.strip()=="UNKNOWN" for v in a)
        print(name,expected["correct"],"paired",expected["paired"],"integers",numbers,
              "UNKNOWN",unknown,"incorrect abstentions",unknown-expected["abstentions"])
    for mode in ("direct","routed","explicit"):
        gates = {**retention["dev"],**{k:retention[k] for k in ("public","reading","code","blind")}}
        limits = dict(article=128,guard=864,tasks=282,reading=80,code=48,blind=32,public=143)
        for key,n in limits.items():
            validate(gates[key][mode],n)
        if mode!="explicit" and (gates["public"][mode]!=study["changes"][mode]
                or gates["blind"][mode]!=study["changes"][mode+"_blind"]):
            raise ValueError("Transition drift")
        print(mode,{k:(x[mode]["before"],x[mode]["after"],len(x[mode]["lost"])) for k,x in gates.items()})
        print("Eligible",all(not v[mode]["lost"] for v in gates.values())
              and gates["blind"][mode]["gains"]>0 and gates["public"][mode]["gains"]>0)


if __name__=="__main__":
    report()
