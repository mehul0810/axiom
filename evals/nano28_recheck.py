"""Independently replay the 2.6 parent when the archived 2.7 policy abstained."""
import json
from pathlib import Path
import sys

if __name__=="__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root),str(root/"src")]

from evals.nano28_worker import CAP,Planner,completion,model_session,nano
from model.nano26 import guarded


def run(rows,mode):
    if mode!="prior" or any(set(c)!={"id","prompt"} for c in rows):
        raise ValueError("Expected only prior prompts")
    planner,tok = Planner("eco"),nano.Tokenizer()
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        base = guarded.load()
        replies = []
        for c in rows:
            cap = 160 if c["id"].startswith("rephrased-") else CAP
            ids = nano.prompt_ids(tok,c["prompt"],cap)
            if planner(cap).check().max_tokens<cap:
                raise ValueError("Insufficient replay budget")
            replies.append(dict(id=c["id"],prompt_tokens=len(ids),
                                **completion(*base.generate(mx,tok,ids,cap))))
        return replies


if __name__=="__main__":
    json.dump(run(json.load(sys.stdin),sys.argv[1]),sys.stdout)
