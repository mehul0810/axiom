"""Compare affected familiar answers on the old and new command paths."""
from collections import Counter
import json

from axiom_resources import Planner,model_session
from evals import nano13_retention,nano18_worker as worker,public
from model.nano import __main__ as nano
from model.nano12.prepare import REHEARSE
from model.nano12.runtime import generate
from model.nano18 import runtime


def compare():
    pin = worker.checked()
    tok = nano.Tokenizer()
    data = list(nano13_retention.turns(tok))
    if Counter(k for k,_,_ in data)!=dict(original=1024,**dict.fromkeys(REHEARSE,128)):
        raise ValueError("Wrong familiar prompts")
    planner = Planner("eco")
    cap = pin["max_tokens"]
    counts = {}
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        net = runtime.load()
        for i,(kind,text,expected) in enumerate(data):
            if i%100==0:
                planner.before_load()
            c = counts.setdefault(kind,Counter())
            c["total"]+=1
            ids = nano.prompt_ids(tok,text,cap)
            if net.decide(tok.decode(ids[2:-1]))[0]=="parent":
                continue
            if planner(cap).check().max_tokens<cap:
                raise ValueError("Insufficient budget")
            a = generate(mx,net.parent,tok,ids,cap)
            b = runtime.generate_counted(mx,net,tok,ids,cap)[:2]
            c["affected"]+=1
            c["changed"]+=a!=b
            c["wins"]+=a!=(expected,True) and b==(expected,True)
            c["losses"]+=a==(expected,True) and b!=(expected,True)
    if worker.checked()!=pin:
        raise ValueError("Changed candidate")
    return dict(counts=counts,packet=public.digest(data),weights=pin["package"]["weights"])


if __name__=="__main__":
    print(json.dumps(compare(),sort_keys=True,indent=2))
