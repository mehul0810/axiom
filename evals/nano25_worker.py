"""Prompt-only reader decisions. Unchanged earlier paths need no regeneration."""
import json
from pathlib import Path
import sys

if __name__=="__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root),str(root/"src")]

from axiom_resources import Planner,model_session
from evals.nano21_worker import completion
from model.nano import __main__ as nano
from model.nano25 import runtime


def run(requests):
    tok,planner = nano.Tokenizer(),Planner("eco")
    rows = []
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = runtime.load()
        for i,item in enumerate(requests):
            if set(item)!={"id","prompt"}:
                raise ValueError("Expected prompt only")
            if i%32==0:
                planner.before_load()
            key = str(item["id"])
            cap = 160 if key.startswith("rephrased-") else 384
            ids = nano.prompt_ids(tok,item["prompt"],cap)
            before,after = net.attempt(mx,tok,ids,cap,planner)
            row = dict(id=item["id"],prompt_tokens=len(ids),route="inherit")
            if after is not None:
                row.update(route=after[3],before=completion(*before),after=completion(*after))
            rows.append(row)
    return rows


if __name__=="__main__":
    json.dump(run(json.load(sys.stdin)),sys.stdout)
