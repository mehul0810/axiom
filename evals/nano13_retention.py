"""Additional diagnostic on earlier development turns. No new model selection."""
from collections import Counter
import json

from axiom_resources import Planner,model_session
from evals import nano13_worker as worker
from model.nano import __main__ as nano
from model.nano.tokenizer import ASSISTANT,EOS,USER
from model.nano11 import train
from model.nano12 import prepare
from model.nano12.runtime import generate
from model.nano13 import runtime


def turns(tok):
    for ids,expected in nano.dev_cases(tok):
        yield "original",tok.decode(ids[2:-1]),expected
    arrays = train.checked_data(json.loads((train.HERE/"experiment.json").read_text()))
    for kind in prepare.REHEARSE:
        for row in arrays["dev-"+kind]:
            for i,t in enumerate(row):
                if t==USER:
                    start = i+1
                elif t==ASSISTANT:
                    prompt = tok.decode(row[start:i].tolist())
                    reply = i+1
                elif t==EOS:
                    yield kind,prompt,tok.decode(row[reply:i].tolist())


def inspect(mx,net,tok,data,planner):
    # If both models defer, the identical frozen language path has identical
    # inputs. Run both decoders when the new head can alter a response.
    counts = {}
    cap = 384
    for i,(kind,prompt,expected) in enumerate(data):
        if i%100==0:
            planner.before_load()
        c = counts.setdefault(kind,Counter())
        c["total"]+=1
        if net.parent.span(prompt) is not None or net.span(prompt) is None:
            continue
        if planner(cap).check().max_tokens<cap:
            raise ValueError("Insufficient budget")
        ids = nano.prompt_ids(tok,prompt,cap)
        a,b = (generate(mx,m,tok,ids,cap) for m in (net.parent,net))
        c["new_actions"]+=1
        c["changed"]+=a!=b
        c["wins"]+=a!=(expected,True) and b==(expected,True)
        c["losses"]+=a==(expected,True) and b!=(expected,True)
    return counts


def main():
    pin = worker.checked()
    tok = nano.Tokenizer()
    data = list(turns(tok))
    if Counter(k for k,_,_ in data)!=dict(original=1024,**dict.fromkeys(prepare.REHEARSE,128)):
        raise ValueError("Incomplete familiar validation split")
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        net = runtime.load(runtime.EXPORT,runtime.verify())
        runtime.verify_parent(net)
        counts = inspect(mx,net,tok,data,planner)
    print(json.dumps(dict(weights=pin["weights"],counts=counts)))


if __name__=="__main__":
    main()
