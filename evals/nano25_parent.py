"""Prompt-only frozen comparisons. Never pass references to a model."""
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/"src")]

from axiom_resources import Planner, model_session
from evals.nano21_worker import completion
from evals.public_worker import CAP
from model.nano import __main__ as nano
from model.nano24 import preserved, runtime

BASE, RAW = "axiom-nano-2.4", "axiom-nano-2.4-lm"
KEEP, OLD = "axiom-nano-2.4-preserved", "axiom-nano-2.3-lm"
NAMES = BASE, RAW, KEEP, OLD


def run(requests):
    planner, tok = Planner("eco"), nano.Tokenizer()
    arms = {k:dict(model=k,cases=[]) for k in NAMES}
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        policy = preserved.load()
        for item in requests:
            if set(item)!={"id","prompt"} or planner(CAP).check().max_tokens<CAP:
                raise ValueError("Expected only a prompt and ID at full budget")
            ids = nano.prompt_ids(tok,item["prompt"],CAP)
            replies = {
                BASE:runtime.generate_counted(mx,policy.trial,tok,ids,CAP),
                RAW:runtime.generate_counted(mx,policy.trial,tok,ids,CAP,raw=True),
                KEEP:policy.generate(mx,tok,ids,CAP),
                OLD:(*nano.generate_counted(mx,policy.parent.parent.language,tok,ids,CAP),"language")
            }
            for k,reply in replies.items():
                arms[k]["cases"].append(dict(id=item["id"],prompt_tokens=len(ids),**completion(*reply)))
    return arms


if __name__=="__main__":
    json.dump(run(json.load(sys.stdin)),sys.stdout)
