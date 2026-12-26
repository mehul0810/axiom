"""Prompt-only raw generation. The model gets token IDs only."""
import json
from pathlib import Path
import sys

if __name__=="__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root),str(root/"src")]

from evals.nano28_worker import CAP, Planner, completion, model_session, nano, RAW

KEY = "axiom-nano-2.9-lm"


def run(requests,key):
    if key not in (KEY,RAW) or any(set(r)!={"id","prompt"} for r in requests):
        raise ValueError("Expected prompt-only requests")
    planner,tok = Planner("eco"),nano.Tokenizer()
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        if key==RAW:
            from model.nano28.runtime import load
            net = load(raw=True)
        else:
            from model.nano29.runtime import load
            net = load()
        rows = []
        for i,item in enumerate(requests):
            if i%32==0:
                planner.before_load()
            ids = nano.prompt_ids(tok,item["prompt"],CAP)
            if planner(CAP).check().max_tokens<CAP:
                raise ValueError("Insufficient generation budget")
            row = completion(*nano.generate_counted(mx,net,tok,ids,CAP),"language")
            rows.append(dict(id=item["id"],prompt_tokens=len(ids),**row))
            if (i+1)%50==0:
                print(key,i+1,"of",len(requests),file=sys.stderr,flush=True)
        return dict(model=key,cases=rows)


if __name__=="__main__":
    json.dump(run(json.load(sys.stdin),sys.argv[1]),sys.stdout)
