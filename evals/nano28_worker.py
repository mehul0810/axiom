"""Prompt-only Nano workers. Never import assessment data into inference."""
import json
from pathlib import Path
import sys

if __name__=="__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root),str(root/"src")]

from evals.nano27_worker import CAP, Planner, completion, model_session, nano
from model.nano27 import runtime as prior, reading

BASE, OLD = "axiom-nano-2.7-reading", "axiom-nano-2.7-lm"
KEY, RAW = "axiom-nano-2.8", "axiom-nano-2.8-lm"


def parent():
    stamp = reading.verify()
    previous = prior.load()
    if stamp!=reading.verify():
        raise ValueError("Changed 2.7 reader")
    return reading.Decoder(previous.parent,previous.params)


def run(requests,mode):
    if mode not in ("controls","candidate","history") or any(set(r)!={"id","prompt"} for r in requests):
        raise ValueError("Expected prompt-only requests")
    planner,tok = Planner("eco"),nano.Tokenizer()
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        base = parent()
        if mode=="controls":
            net,keys = prior.load(raw=True),(BASE,OLD)
        else:
            from model.nano28 import runtime
            model = runtime.load(parent=base)
            if mode=="candidate":
                net,keys = runtime.load(raw=True),(KEY,RAW)
            else:
                keys = ()
        arms = {k:dict(model=k,cases=[]) for k in keys}
        history = []
        for i,item in enumerate(requests):
            if i%32==0:
                planner.before_load()
            cap = 160 if mode=="history" and str(item["id"]).startswith("rephrased-") else CAP
            ids = nano.prompt_ids(tok,item["prompt"],cap)
            if mode=="history" and model.propose(tok.decode(ids[2:-1])) is None:
                continue
            if planner(cap).check().max_tokens<cap:
                raise ValueError("Insufficient generation budget")

            def reply(output):
                return dict(id=item["id"],prompt_tokens=len(ids),**completion(*output))

            if mode=="history":
                history.append(dict(index=i,before=reply(base.generate(mx,tok,ids,cap))))
                continue
            policy = base if mode=="controls" else model
            arms[keys[0]]["cases"].append(reply(policy.generate(mx,tok,ids,cap)))
            arms[keys[1]]["cases"].append(reply((*nano.generate_counted(mx,net,tok,ids,cap),"language")))
            if (i+1)%50==0:
                print(mode,i+1,"of",len(requests),file=sys.stderr,flush=True)
        return history if mode=="history" else arms


if __name__=="__main__":
    json.dump(run(json.load(sys.stdin),sys.argv[1]),sys.stdout)
