"""Verify changed answers on every familiar turn for both practice policies."""
from collections import Counter
import json

from axiom_resources import Planner,model_session
from evals import nano13_retention as familiar,nano17_worker as worker
from model.nano import __main__ as nano
from model.nano12.runtime import generate
from model.nano17 import runtime


def main(worker=worker,runtime=runtime,*,bridge=False):
    pin = worker.checked()
    planner = Planner("eco")
    tok = nano.Tokenizer()
    counts = {name:{} for name in worker.KEYS}
    cap = pin["max_tokens"]
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        net = runtime.load()
        reference = net.parent.parent if bridge else net.parent
        for kind,q,expected in familiar.turns(tok):
            ids = nano.prompt_ids(tok,q,cap)
            q = tok.decode(ids[2:-1])
            original = None
            for name,mode in zip(worker.KEYS,("fixed","adaptive"),strict=True):
                row = counts[name].setdefault(kind,Counter())
                row["total"]+=1
                if net.actions.propose(q,mode) is None:
                    # A bridge deferral can still use an original 1.7 action.
                    if not bridge or net.parent.actions.propose(q,mode) is None:
                        continue
                if planner(cap).check().max_tokens<cap:
                    raise ValueError("Insufficient budget")
                if original is None:
                    original = generate(mx,reference,tok,ids,cap)
                net.mode = mode
                actual = generate(mx,net,tok,ids,cap)
                row["new_actions"]+=1
                row["changed"]+=original!=actual
                row["wins"]+=original!=(expected,True) and actual==(expected,True)
                row["losses"]+=original==(expected,True) and actual!=(expected,True)
    print(json.dumps(dict(weights=pin["package"]["weights"],counts=counts),sort_keys=True,indent=2))


if __name__=="__main__":
    main()
