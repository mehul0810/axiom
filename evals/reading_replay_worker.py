"""Prompt-only generation for the selected diagnostic on the original 384-token contract."""
import json
from pathlib import Path
import sys

if __name__=="__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root),str(root/"src")]

from evals.nano29_worker import CAP,Planner,completion,model_session,nano
from model.nano_lab import reading_fit


def run(rows,key):
    if not rows or any(set(r)!={"prompt","id"} for r in rows):
        raise ValueError("Expected prompt-only requests")
    tok,planner = nano.Tokenizer(),Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net,identity = reading_fit.load(key)
        answers = []
        for i,r in enumerate(rows,1):
            if planner(CAP).check().max_tokens<CAP:
                raise ValueError("Insufficient generation budget")
            ids = nano.prompt_ids(tok,r["prompt"],CAP)
            answer = completion(*nano.generate_counted(mx,net,tok,ids,CAP),"language")
            answers.append(dict(id=r["id"],prompt_tokens=len(ids),**answer))
            if i%100==0:
                print(key,i,"of",len(rows),file=sys.stderr,flush=True)
    return dict(model=key,identity=identity,cases=answers)


if __name__=="__main__":
    json.dump(run(json.load(sys.stdin),sys.argv[1]),sys.stdout)
