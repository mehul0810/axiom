"""Prompt-only integrated 2.3 and raw generator controls."""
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
from model.nano23 import runtime

BASE, RAW = "axiom-nano-2.3","axiom-nano-2.3-lm"


def run(requests):
    planner,tok = Planner("eco"),nano.Tokenizer()
    arms = {k:dict(model=k,cases=[]) for k in (BASE,RAW)}
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = runtime.load()
        for item in requests:
            if set(item)!={"id","prompt"} or planner(CAP).check().max_tokens<CAP:
                raise ValueError("Expected prompt only at full budget")
            ids = nano.prompt_ids(tok,item["prompt"],CAP)
            for k in arms:
                if k==BASE:
                    reply = runtime.generate_counted(mx,net,tok,ids,CAP)
                else:
                    reply = (*nano.generate_counted(mx,net.parent.language,tok,ids,CAP),"language")
                arms[k]["cases"].append(dict(id=item["id"],prompt_tokens=len(ids),**completion(*reply)))
    return arms


if __name__=="__main__":
    json.dump(run(json.load(sys.stdin)),sys.stdout)
