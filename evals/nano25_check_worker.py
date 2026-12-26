"""Answer prompt-only follow-up requests with the already frozen models."""
import json
from pathlib import Path
import sys

if __name__=="__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root),str(root/"src")]

from axiom_resources import Planner,model_session
from evals.nano21_worker import completion
from evals.public_worker import CAP
from model.nano import __main__ as nano
from model.nano24 import runtime as primary
from model.nano25 import runtime,extract

BASE,KEY,DIRECT = "axiom-nano-2.4","axiom-nano-2.5","extract"


def run(requests):
    planner,tok = Planner("eco"),nano.Tokenizer()
    params = extract.load()
    arms = {k:dict(model=k,cases=[]) for k in (BASE,KEY,DIRECT)}
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = runtime.load()
        for item in requests:
            if set(item)!={"id","prompt"} or planner(CAP).check().max_tokens<CAP:
                raise ValueError("Expected prompt only at full budget")
            ids = nano.prompt_ids(tok,item["prompt"],CAP)
            choice = extract.answer(params,item["prompt"])
            # An abstention is recorded as an empty answer and a stop, never a pass.
            replies = {
                BASE:primary.generate_counted(mx,net.parent.trial,tok,ids,CAP),
                KEY:net.generate(mx,tok,ids,CAP),
                DIRECT:runtime.completion(tok,choice or "","extract" if choice else "abstain",CAP)
            }
            for k,reply in replies.items():
                arms[k]["cases"].append(dict(id=item["id"],prompt_tokens=len(ids),**completion(*reply)))
    return arms


if __name__=="__main__":
    json.dump(run(json.load(sys.stdin)),sys.stdout)
