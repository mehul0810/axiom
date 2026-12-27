"""Score complete paired questions. Do not treat correlated items as independent."""
from collections import Counter
import math

import numpy as np


def choose(options,scores):
    if (len(scores)!=4 or len(set(options))!=4 or len(options)!=4
            or any(type(s) not in (float,int) or not math.isfinite(s) for s in scores)):
        raise ValueError("Invalid ranking")
    best = max(scores)
    return options[scores.index(best)] if scores.count(best)==1 else None


def predictions(row,response):
    options = row["choices"]
    i = options.index(row["expected"])
    scores,control = response["scores"],response["control"]
    if (len(response["rank"])!=4 or len(response["lengths"])!=4 or
            any(type(n) is not int or n<1 for n in response["rank"]+response["lengths"])
            or any(n>32 for n in response["lengths"]) or not isinstance(response["answer"],str)
            or any(v>0.0001 for v in scores+control)):
        raise ValueError("Invalid likelihood or generation")
    pick = choose(options,scores)
    answer = response["answer"].strip()
    adjusted = choose(options,[p-q for p,q in zip(scores,control,strict=True)])
    return dict(exact=answer,ranked=pick,no_passage=choose(options,control),
                adjusted=adjusted,first=response["rank"][i],off_list=answer not in options,
                length=response["lengths"][i],correct=row["expected"])


def paired_interval(values):
    """Percentile interval for a mean or difference, resampling entire pairs."""
    pairs = np.asarray(values,dtype=float).reshape(-1,2).mean(axis=1)
    draws = np.random.default_rng(29041).choice(pairs,(10000,len(pairs)))
    return [round(float(x),2) for x in np.percentile(draws.mean(axis=1)*100,[2.5,97.5])]


def outcomes(values,method):
    return [int(v[method]==v["correct"]) for v in values]


def summarize(values):
    if not values or len(values)%2 or any(a["correct"]==b["correct"]
            for a,b in zip(values[::2],values[1::2],strict=True)):
        raise ValueError("Missing contrast")
    result = dict(total=len(values),outside_options=sum(v["off_list"] for v in values),
                  gold_first_rank_median=float(np.median([v["first"] for v in values])),
                  gold_first_top1=sum(v["first"]==1 for v in values))
    for method in ("exact","ranked","no_passage","adjusted"):
        hits = outcomes(values,method)
        result[method] = dict(correct=sum(hits),both=sum(x*y for x,y in zip(hits[::2],hits[1::2],strict=True)),
            unchanged=sum(a[method] is not None and a[method]==b[method]
                          for a,b in zip(values[::2],values[1::2],strict=True)),
            ties=sum(v[method] is None for v in values),ci95_pct=paired_interval(hits))
    full,control = outcomes(values,"ranked"),outcomes(values,"no_passage")
    delta = [a-b for a,b in zip(full,control,strict=True)]
    result["passage"] = dict(gains=delta.count(1),losses=delta.count(-1),
                             delta_pp=round(100*sum(delta)/len(values),2),ci95_pp=paired_interval(delta))
    return result


def report(rows,outputs):
    values = [predictions(r,v) for r,v in zip(rows,outputs,strict=True)]
    summary = summarize(values)
    for name in ("skill","change"):
        summary[name] = {k:summarize([v for r,v in zip(rows,values,strict=True) if r[name]==k])
                         for k in sorted({r[name] for r in rows})}
    summary["gold_by_mention"] = [sum(r["position"]==i for r in rows) for i in range(4)]
    summary["token_lengths"] = {str(k):v for k,v in sorted(Counter(v["length"] for v in values).items())}
    return summary


def decision(summary):
    n = summary["total"]
    hits = summary["ranked"]["correct"]
    if (hits*2>=n and summary["ranked"]["both"]*10>=n
            and (hits-summary["no_passage"]["correct"])*10>=n):
        return "copy"
    return "contrast"


def compare(rows,left,right):
    a,b = ([predictions(row,x) for row,x in zip(rows,res,strict=True)] for res in (left,right))
    result = {}
    for method in ("ranked","exact"):
        delta = [y-x for x,y in zip(outcomes(a,method),outcomes(b,method),strict=True)]
        result[method] = dict(gains=delta.count(1),losses=delta.count(-1),ci95_pp=paired_interval(delta))
    return result
