"""Recount matched reports and apply the frozen Nano 1.1 scale criteria."""
import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path

from . import blind11, public, public_transfer, public_worker


def paired(a,b):
    if len(a)!=len(b):
        raise ValueError("Incomplete pairs")
    wins = Counter()
    losses = Counter()
    for old,new in zip(a,b,strict=True):
        if (old["id"],old["suite"])!=(new["id"],new["suite"]):
            raise ValueError("Unmatched transfer pair")
        if old["passed"]!=new["passed"]:
            (wins if new["passed"] else losses)[new["suite"]]+=1
    n,m = sum(wins.values()),sum(losses.values())
    p = min(1.,2*sum(comb(n+m,i) for i in range(min(n,m)+1))/2**(n+m))
    return dict(wins=n,losses=m,improved_categories=len(wins-losses),p=p)


def recount(packet, arm, *, regrade):
    """Verify per-prompt results without re-executing any public code submissions."""
    scores = dict.fromkeys((c["suite"] for c in packet),0)
    for case,row in zip(packet,arm["cases"],strict=True):
        if (row["id"]!=case["id"] or row["suite"]!=case["suite"] or
                row["prompt_sha256"]!=public.digest(case["prompt"]) or
                type(row["passed"]) is not bool or
                row["finish_reason"] not in ("stop","length") or
                not 0<row["generation_tokens"]<=384 or
                not 0<row["prompt_tokens"]<=2048-384):
            raise ValueError("Invalid paired row")
        if regrade and public_transfer.grade(case,row["answer"])!=row["passed"]:
            raise ValueError("Grade mismatch")
        scores[row["suite"]] += row["passed"]
    count = sum(scores.values())
    if count!=arm["passed"] or scores!=arm["scores"]:
        raise ValueError("Count mismatch")
    return count


def assess(reports,sha):
    models = (*public_worker.MODELS,public_worker.NANO,public_worker.NANO11)
    counts = {}
    packets = (public.packet(public.CACHE,expanded=True),public_transfer.cases(),blind11.cases())
    for suite,packet,report in zip(("expanded","transfer","blind"),packets,reports,strict=True):
        if tuple(r["model"] for r in report["models"])!=models:
            raise ValueError("Incomplete model set")
        if (report["context"], report["max_tokens"], report["decoding"])!=(2048,384,"greedy"):
            raise ValueError("Unmatched protocol")
        if (report["models"][-1]["provenance"]["weights"]!=sha or
                report["models"][-2]["provenance"]["weights"]!=public_worker.NANO10_SHA256):
            raise ValueError("Wrong checkpoint")
        counts[suite] = {}
        for arm in report["models"]:
            counts[suite][arm["model"]] = recount(packet,arm,regrade=suite!="expanded")
    candidate = public_worker.NANO11
    changes = paired(*(m["cases"] for m in reports[-1]["models"][-2:]))
    passed = (counts["expanded"][candidate]>=7 and
              counts["transfer"][candidate]>counts["transfer"][public_worker.NANO] and
              changes["improved_categories"]>=4 and changes["wins"]>changes["losses"] and changes["p"]<.05)
    return dict(counts=counts,paired=changes,eligible_for_review=passed)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sha256")
    parser.add_argument("reports",nargs=3,type=Path)
    args = parser.parse_args()
    print(json.dumps(assess([json.loads(p.read_text()) for p in args.reports],args.sha256),indent=2))
