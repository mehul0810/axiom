"""Fit numerical intent, reference and operation selectors before blind evaluation."""
import json
from pathlib import Path
from random import Random

from model.nano11.sources import digest
from model.nano27 import fit as prior, runtime as parent
from . import numeric, prepare

PIN = prepare.HERE/"rankers.json"
PARAMS = prepare.RUN/"rankers.json"


def identity():
    parent.verify()
    return prepare.prior.old.files([Path(__file__),Path(numeric.__file__),Path(prior.__file__),
                                    parent.PIN,parent.PARAMS,prepare.PIN])


def groups(rows,extra,kind):
    rng = Random(2806)
    for e in rows:
        for i,k in enumerate(("extract","compute")):
            if kind not in (k,"intent"):
                continue
            desc = numeric.describe(e["passage"],e[k])
            if kind=="intent":
                yield numeric.features.intent(desc),i
            elif kind=="extract":
                yield [x for x,_ in desc[0]],e["index"]
            else:
                target = tuple(e["expression"])
                if len(target)==3 and target[0]>target[1] and target[2] in ("+","*"):
                    target = target[1],target[0],target[2]
                # Bound the optimizer matrix while retaining a mix of competing
                # operations and alternative operand bindings. No answer matching.
                candidates = dict(numeric.options(e["facts"],desc,extra))
                chosen = candidates.pop(target)
                alternatives = list(candidates.values())
                yield [chosen,*rng.sample(alternatives,min(12,len(alternatives)))],0


def calibrate(params,dev):
    checks = [(numeric.parse(q),a) for k,q,a in dev if k in ("extract","compute")]
    trials = []
    for weight in (0.,1.,2.):
        params["prior"]=weight
        scores = [(numeric.score(params,parts) if parts else None,a) for parts,a in checks]
        for margin in (0.,.1,.25,.5,1.):
            hits = [bool(proposed and proposed[1]>=margin and proposed[0].value==a) for proposed,a in scores]
            count = sum(1 for p,_ in scores if p and p[1]>=margin)
            pairs = sum(a and b for a,b in zip(hits[::2],hits[1::2],strict=True))
            trials.append(dict(prior=weight,margin=margin,total=len(hits),answers=count,
                               compute=sum(hits[1::2]),exact=sum(hits),pairs=pairs))
    best = max(trials,key=lambda r:(r["pairs"],r["compute"],r["exact"],-r["answers"]))
    if best["answers"]<len(checks)//2:
        raise ValueError("Inadequate validation coverage")
    params.update(prior=best["prior"],margin=best["margin"])
    return dict(best=best,trials=trials)


def main():
    if PIN.exists():
        raise FileExistsError(PIN)
    stamp = identity()
    pool,_,_,rows = prepare.read()
    previous = json.loads(parent.PARAMS.read_text())
    extra = sorted({tuple(e["expression"]) for e in rows if len(e["expression"])>3},key=str)
    params,counts = dict(extra=extra),{}
    for kind in ("intent","extract","compute"):
        params[kind],counts[kind] = prior.optimize(groups(rows,extra,kind),previous[kind])
        print(kind,counts[kind],flush=True)
    params["intent"]["semantic"]=params["compute"]["semantic"]=1.
    metrics = calibrate(params,pool["dev"])
    if identity()!=stamp:
        raise ValueError("Changed ranker inputs")
    if not PARAMS.exists():
        prepare.save(PARAMS,params)
    if json.loads(PARAMS.read_text())!=json.loads(json.dumps(params)):
        raise ValueError("Different earlier fit")
    prepare.save(PIN,dict(identity=stamp,groups=counts,params=digest(PARAMS),**metrics))
    print("Development proposals",metrics["best"])


if __name__=="__main__":
    main()
