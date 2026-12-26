"""Prompt-only follow-up with exact token-level comparison against its own frozen trunk."""
import json
from pathlib import Path
import sys
if __name__=="__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root),str(root/"src")]

from evals.nano29_worker import CAP,Planner,completion,model_session,nano
from model.nano29 import separate
from model.nano.tokenizer import BOS,EOS,USER,ASSISTANT

KEY = "axiom-nano-2.9-separate"


def generate(mx,net,tok,ids):
    tokens,cache = [],None
    for j in range(CAP):
        x = mx.array([ids])
        raw,_ = net.base(x,None if cache is None else cache[:-1],only_last=True)
        out,cache = net(x,cache,only_last=True)
        a,b = mx.stack([raw[0,0].argmax(),out[0,0].argmax()]).tolist()
        if a!=b and (not j or b!=EOS or a in (BOS,EOS,USER,ASSISTANT)):
            raise ValueError("Unexpected content change")
        if b in (BOS,EOS,USER,ASSISTANT):
            return tok.decode(tokens),True,j+1
        tokens.append(b)
        ids = [b]
    return tok.decode(tokens),False,CAP


def run(rows,key):
    if key!=KEY or not rows or any(set(c)!={"id","prompt"} for c in rows):
        raise ValueError("Expected prompt-only comparison")
    planner,tok = Planner("eco"),nano.Tokenizer()
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = separate.load()
        answers = []
        for i,c in enumerate(rows):
            if i%32==0:
                planner.before_load()
            ids = nano.prompt_ids(tok,c["prompt"],CAP)
            if planner(CAP).check().max_tokens<CAP:
                raise ValueError("Insufficient output budget")
            value = completion(*generate(mx,net,tok,ids),"language")
            answers.append(dict(id=c["id"],prompt_tokens=len(ids),**value))
            if (i+1)%100==0:
                print(i+1,"of",len(rows),flush=True,file=sys.stderr)
        return dict(model=key,cases=answers)


if __name__=="__main__":
    json.dump(run(json.load(sys.stdin),sys.argv[1]),sys.stdout)
