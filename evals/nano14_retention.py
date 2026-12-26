"""Replay only potentially changed outputs on the same 1,792 familiar prompts as 1.3."""
from collections import Counter
import json

from axiom_resources import Planner,model_session
from evals import nano13_retention as familiar,nano14_worker as worker
from model.nano.tokenizer import Tokenizer
from model.nano12.prepare import REHEARSE
from model.nano14 import runtime


def main():
    pin = worker.checked()
    tok = Tokenizer()
    data = list(familiar.turns(tok))
    if Counter(k for k,_,_ in data)!=dict(original=1024,**dict.fromkeys(REHEARSE,128)):
        raise ValueError("Incomplete familiar split")
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        net = runtime.load(runtime.EXPORT,runtime.verify())
        runtime.verify_parent(net)
        counts = familiar.inspect(mx,net,tok,data,planner)
    print(json.dumps(dict(weights=pin["weights"],counts=counts)))


if __name__=="__main__":
    main()
