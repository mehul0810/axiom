"""Greedy standalone Nano 2.5 generation. Only IDs and prompts enter this process."""
import json
from pathlib import Path
import sys

if __name__=="__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root),str(root/"src")]

from axiom_resources import Planner, model_session
from evals.nano21_worker import completion
from evals.public_worker import CAP
from model.nano import __main__ as nano
from model.nano21 import apple

RAW = "axiom-nano-2.5-lm"


def run(requests,path,sha):
    if any(set(r)!={"id","prompt"} for r in requests):
        raise ValueError("Expected only IDs and prompts")
    planner,tok = Planner("eco"),nano.Tokenizer()
    rows = []
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        planner.before_load()
        net = apple.language(Path(path),sha)
        for i,r in enumerate(requests):
            if i and i%32==0:
                planner.before_load()
            if planner(CAP).check().max_tokens<CAP:
                raise ValueError("Insufficient generation budget")
            ids = nano.prompt_ids(tok,r["prompt"],CAP)
            reply = nano.generate_counted(mx,net,tok,ids,CAP)
            rows.append(dict(id=r["id"],prompt_tokens=len(ids),**completion(*reply,"language")))
    return dict(model=RAW,weights=sha,cases=rows)


if __name__=="__main__":
    json.dump(run(json.load(sys.stdin),*sys.argv[1:]),sys.stdout)
