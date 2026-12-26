"""Train four conditional rankers. Pick abstention thresholds on unseen development scenes."""
import json
from pathlib import Path

import numpy as np

from model.nano11.sources import digest
from model.nano26 import runtime as parent
from . import arithmetic, diagnostics, features, prepare, selector

PARAMS = prepare.RUN / "selector.json"
PIN = prepare.HERE / "rankers.json"


def identity():
    parent.verify()
    return prepare.old.files([Path(__file__), Path(features.__file__), Path(selector.__file__),
                              Path(selector.semantics.__file__),Path(diagnostics.__file__),
                              Path(arithmetic.__file__), prepare.PIN, parent.PIN, parent.PARAMS])


def optimize(groups, initial=None):
    """Listwise log loss, sparse coordinate representation and diagonal AdaGrad."""
    vocab, offsets, targets = {}, [0], []
    rows, columns, values = [], [], []
    for options, target in groups:
        if not 0 <= target < len(options):
            raise ValueError("Missing oracle choice")
        targets.append(offsets[-1]+target)
        for i, features_ in enumerate(options,offsets[-1]):
            for key,value in features_.items():
                if value:
                    columns.append(vocab.setdefault(key,len(vocab)))
                    rows.append(i)
                    values.append(value)
        offsets.append(offsets[-1]+len(options))
    if not targets or not vocab:
        raise ValueError("Empty ranking problem")
    rows, columns, values = map(np.asarray,(rows,columns,values))
    origin = np.array([(initial or {}).get(k,0.) for k in vocab], dtype=np.float64)
    weights = origin.copy()
    history = np.full_like(weights,1e-7)
    lengths, starts = np.diff(offsets), np.array(offsets[:-1])
    for _ in range(75):
        scores = np.bincount(rows, weights[columns]*values, minlength=offsets[-1])
        probs = np.exp(scores-np.repeat(np.maximum.reduceat(scores,starts),lengths))
        probs /= np.repeat(np.add.reduceat(probs,starts),lengths)
        probs[targets] -= 1
        grad = np.bincount(columns, probs[rows]*values)/len(targets) + .002*(weights-origin)
        history += grad**2
        weights -= .55*grad/np.sqrt(history)
    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite ranker")
    return dict(zip(vocab,weights.tolist(),strict=True)),len(targets)


def numeric_groups(rows, extra, kind):
    for e in rows:
        if kind == "intent":
            for i, k in enumerate(("extract","compute")):
                yield features.intent(features.describe(e["passage"],e[k])), i
        elif kind == "extract":
            choices = features.describe(e["passage"],e["extract"])[0]
            yield [x for x,_ in choices],e["index"]
        else:
            desc = features.describe(e["passage"],e["compute"])
            # Use the reviewed derivation, never label a coincidentally equal expression.
            target = e["expression"]
            if len(target)==3 and target[2] in ("+","*") and target[0]>target[1]:
                target = [target[1],target[0],target[2]]
            candidates = list(features.programs_for(e["facts"],desc,extra,with_program=True))
            yield [f for p,f in candidates],[p for p,f in candidates].index(tuple(target))


def text_groups(rows):
    for e in rows:
        pair = []
        for question, answer in zip(e["questions"],e["answers"],strict=True):
            spans = [("unknown",{}),*features.spans(e["passage"],question.rstrip("?"))]
            labels = [s for s,_ in spans]
            if len(labels)<2 or labels.count(answer)!=1:
                break
            pair.append(([x for _,x in spans],labels.index(answer)))
        if len(pair)==2:
            yield from pair


def calibrate(rows, params):
    """Reward a correct proposal twice the penalty for an incorrect one."""
    dev = [(selector.predict(params,q), a) for _,q,a in rows]
    metrics = {}
    for kind in ("extract","compute","language"):
        offered = [(c.margin,c.answer==a) for c,a in dev if c and c.kind==kind]
        trials = []
        for threshold in (0.,.15,.3,.5,1.,2.,4.,1e6):
            hits = [ok for margin,ok in offered if margin>=threshold]
            trials.append(dict(threshold=threshold, correct=sum(hits), wrong=len(hits)-sum(hits)))
        winner = max(trials,key=lambda r:(2*r["correct"]-r["wrong"],r["correct"],r["threshold"]))
        params["margins"][kind] = winner["threshold"]
        metrics[kind] = dict(proposed=len(offered),selected=winner)
    hits = [bool(c and c.answer==a and c.margin>=params["margins"][c.kind]) for c,a in dev]
    return dict(by_prediction=metrics, total=len(dev), exact=sum(hits),
                pairs=sum(x and y for x,y in zip(hits[::2],hits[1::2],strict=True)))


def main():
    if PIN.exists():
        raise FileExistsError(PIN)
    stamp = identity()
    pool, rows = prepare.read()
    simple = list(diagnostics.examples())
    screen = prepare.Filter({prepare.normal(q) for group in pool.values() for _,q,_ in group}
                            | {prepare.normal(c["prompt"]) for c in prepare.controls.cases()})
    if any(screen.matches(q) for _,q,_ in simple):
        raise ValueError("Developer probe overlaps a lesson or blind check")
    extra = sorted({tuple(e["expression"]) for e in rows["numbers"] if len(e["expression"])>3}, key=str)
    params, counts = dict(extra=extra,margins={}), {}
    for kind in ("intent","extract","compute"):
        params[kind],counts[kind] = optimize(numeric_groups(rows["numbers"],extra,kind))
        print(kind, counts[kind],flush=True)
    weights = json.loads(parent.PARAMS.read_text())["weights"]
    params["language"],counts["language"] = optimize(
        text_groups(rows["language"]),{str(i):v for i,v in enumerate(weights)})
    if counts["language"] < len(rows["language"]):
        raise ValueError("Insufficient complete text pairs")
    params["intent"]["prior"] = params["compute"]["prior"] = 1.
    trials = []
    for weight in (0.,1.,2.):
        params["semantics"] = weight
        metrics = calibrate(pool["dev"]+simple,params)
        trials.append(dict(weight=weight,dev=metrics,margins=dict(params["margins"])))
    winner = max(trials,key=lambda t:(t["dev"]["pairs"],t["dev"]["exact"]))
    params.update(semantics=winner["weight"],margins=winner["margins"])
    evaluation = winner["dev"]
    if identity()!=stamp:
        raise ValueError("Changed ranking inputs")
    if not PARAMS.exists():
        prepare.save(PARAMS,params)
    if json.loads(PARAMS.read_text()) != json.loads(json.dumps(params)):
        raise ValueError("Different prior run")
    prepare.save(PIN,dict(identity=stamp,groups=counts,dev=evaluation,
                          trials=trials,selected=winner["weight"],params=digest(PARAMS)))
    print(counts,evaluation)


if __name__=="__main__":
    main()
