"""Matched CPU preparation times and paired GPU training receipts."""
import argparse
import hashlib
from itertools import islice
import json
import math
from statistics import median
import time

import numpy as np

from model.nano import tokenizer as t
from model.nano.__main__ import verify
from model.nano11 import prepare, programs, sources
from .encoding import encode_pairs
from .train import ARMS, BATCH, INTERVAL, LAB, load, signature, verify_start


def scalar(tok, pairs):
    for q, a in pairs:
        question, answer = tok.encode(q), tok.encode(a)
        if tok.decode(question)!=q or tok.decode(answer)!=a:
            raise ValueError("Failed round trip")
        yield np.asarray([t.BOS,t.USER,*question,t.ASSISTANT,*answer,t.EOS],np.uint16)


def benchmark():
    """Include interpreter checks, deduplication, exclusions and packing in each run."""
    screen = prepare.Screen(prepare.exclusions())
    tok = t.Tokenizer()

    def pairs():
        seen = set()
        for _,q,a in islice(programs.records(1101),8192):
            key = sources.normal(q)
            if key in seen or screen.matches(key) or screen.matches(sources.normal(a)):
                continue
            seen.add(key)
            yield q,a

    timings = {"scalar":[], "batched":[]}
    sha = None
    for i in range(3):
        methods = [("scalar",scalar),("batched",encode_pairs)]
        for name,method in methods[::1 if i%2==0 else -1]:
            start = time.perf_counter()
            rows = list(method(tok,pairs()))
            data = prepare.packed(rows,2048)
            elapsed = time.perf_counter()-start
            current = hashlib.sha256(data.tobytes()).hexdigest()
            if sha is not None and current!=sha:
                raise ValueError("Changed packed data")
            sha = current
            timings[name].append(elapsed)
    return dict(sha256=sha,examples=len(rows),targets=int(np.count_nonzero(data!=t.BOS)),
                seconds=timings,speedup=median(timings["scalar"])/median(timings["batched"]))


def exports():
    """Require both final weights, the original arrays and the matching training code."""
    data = load()
    total = math.ceil(len(data)/BATCH)
    result = []
    for arm in ARMS:
        meta = verify(LAB/arm/"export")
        if meta["spec"] != signature(total,arm):
            raise ValueError("Unexpected study export")
        verify_start(data,meta,total)
        result.append(meta)
    return result


def paired(dense,projected):
    """Only compare matching, synchronized block boundaries, including the final partial batch."""
    for key in ("study","batch","total","parent","files","trainer","update","mlx"):
        if key not in dense["spec"] or dense["spec"][key]!=projected["spec"].get(key):
            raise ValueError(f"Unmatched study setting: {key}")
    total = dense["spec"]["total"]
    steps = [*range(INTERVAL,total,INTERVAL),total]
    for arm,meta in zip(ARMS,(dense,projected),strict=True):
        blocks = meta["blocks"]
        if (meta["spec"].get("arm")!=arm or total<=0 or meta["step"]!=total
                or [b["step"] for b in blocks]!=steps
                or any(meta[k]!=blocks[-1][k] for k in ("targets","answers"))
                or any(not math.isfinite(b["seconds"]) or b["seconds"]<=0 for b in blocks)):
            raise ValueError(f"Invalid {arm} timing record")
    ratios = []
    for a,b in zip(dense["blocks"],projected["blocks"],strict=True):
        if any(a[k]!=b[k] for k in ("step","targets","answers")):
            raise ValueError("Mismatched work")
        ratios.append(a["seconds"]/b["seconds"])
    seconds = [sum(b["seconds"] for b in r["blocks"]) for r in (dense,projected)]
    return dict(seconds=dict(zip(ARMS,seconds)),speedup=seconds[0]/seconds[1],
                median_block_ratio=median(ratios),faster_blocks=sum(x>1 for x in ratios),
                blocks=len(ratios),tokens_per_second=dict(zip(ARMS,[dense["targets"]/v for v in seconds])))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu",action="store_true")
    if parser.parse_args().cpu:
        result = benchmark()
    else:
        result = paired(*exports())
    print(json.dumps(result,indent=2))
