"""Replay a frozen fallback with no grades, criteria or reference answers."""
from pathlib import Path
import json
import sys

if __name__=="__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root),str(root/"src")]

from axiom_resources import Planner,model_session
from evals.nano21_worker import completion
from model.nano import __main__ as nano
from model.nano24 import preserved


def run(requests):
    tok,planner = nano.Tokenizer(),Planner("eco")
    rows = []
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = preserved.load()
        for i,item in enumerate(requests):
            if set(item)!={"id","prompt"}:
                raise ValueError("Prompt-only requests required")
            if i%32==0:
                planner.before_load()
            key = str(item["id"])
            limit = 160 if key.startswith("rephrased-") else 384
            ids = nano.prompt_ids(tok,item["prompt"],limit)
            text = tok.decode(ids[2:-1])
            if preserved.question(text) or key.startswith("confirmation-"):
                if planner(limit).check().max_tokens<limit:
                    raise ValueError("Insufficient budget")
            before,after = net.attempt(mx,tok,ids,limit)
            row = dict(id=item["id"],prompt_tokens=len(ids),route="inherit")
            if after is not None:
                row.update(route=after[3],before=completion(*before),after=completion(*after))
            elif key.startswith("confirmation-"):
                if before is None:
                    before = preserved.runtime.previous.generate_counted(mx,net.parent,tok,ids,limit)
                row["before"] = completion(*before)
            rows.append(row)
    return rows


if __name__=="__main__":
    json.dump(run(json.load(sys.stdin)),sys.stdout)
