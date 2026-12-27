"""Offline likelihoods of unlabeled continuations and a separate free response."""
from importlib.metadata import version
import json
from pathlib import Path
import sys

if __name__=="__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root),str(root/"src")]

from axiom_resources import Planner,model_session
from model.nano import __main__ as nano
from model.nano29 import separate

BASE,KEY,PROSE = "nano-2.8","nano-2.9","nano-2.9-prose"
CONTROL,CONTRAST = "copy","contrast"
PEERS = ("pythia-70m","smollm2-135m","qwen35-4b")
CAP = 32


def load(key,mx):
    if key in PEERS:
        from evals import reading_peers
        return reading_peers.load(key,mx,CAP)
    tok = nano.Tokenizer()
    if key in (BASE,KEY,PROSE):
        net = separate.load()
        fn = {BASE:net.base,KEY:net,PROSE:net.complete}[key]
        pin = separate.verify()
        info = dict(parent=pin["identity"]["parent"],weights={
            BASE:pin["identity"]["parent"],KEY:separate.runtime.verify()["weights"],PROSE:pin["weights"]}[key])
    elif key in (CONTROL,CONTRAST):
        from model.nano_lab import reading_fit
        fn,info = reading_fit.load(key)
    else:
        raise ValueError("Unknown arm")

    def encode(prompt):
        if key==PROSE:
            return [nano.BOS,*tok.encode(prompt)]
        return nano.prompt_ids(tok,prompt,CAP)

    def generate(prompt):
        return nano.generate_counted(mx,fn,tok,encode(prompt),CAP)[0]

    def option(word):
        return tok.encode((" " if key==PROSE else "")+word)

    return (lambda x:fn(x)[0]),encode,option,generate,dict(
        info,format="plain" if key==PROSE else "roles",precision="fp16",mlx=version("mlx"))


def layout(prefix,choices):
    """Label only the answer, with the first prediction at the last prompt token."""
    import numpy as np
    if not prefix or len(prefix)+CAP>2048 or len(choices)!=4 or len(set(map(tuple,choices)))!=4:
        raise ValueError("Unmatched prompt or options")
    if any(not 1<=len(c)<=CAP for c in choices):
        raise ValueError("Choice length outside budget")
    n = max(map(len,choices))
    x = np.zeros((4,len(prefix)+n-1),dtype=np.int32)
    y = np.zeros((4,n),dtype=np.int32)
    mask = np.zeros_like(y,dtype=np.float32)
    for i,c in enumerate(choices):
        seq = prefix+c[:-1]
        x[i,:len(seq)] = seq
        y[i,:len(c)] = c
        mask[i,:len(c)] = 1
    return x,y,mask


def likelihood(mx,forward,prefix,choices):
    x,y,mask = layout(prefix,choices)
    logits = forward(mx.array(x))[:,len(prefix)-1:].astype(mx.float32)
    target = mx.take_along_axis(logits,mx.array(y)[...,None],axis=-1)[...,0]
    logp = target-mx.logsumexp(logits,axis=-1)
    valid = mx.array(mask)
    mean = (logp*valid).sum(-1)/valid.sum(-1)
    rank = 1+(logits[:,0,:]>target[:,0,None]).sum(-1)
    mx.eval(mean,rank)
    return mean.tolist(),rank.tolist()


def run(key,rows):
    if (not rows or any(set(r)!={"prompt","control","choices"} for r in rows)
            or any(len(r["choices"])!=4 or sorted(set(r["choices"]))!=r["choices"] for r in rows)):
        raise ValueError("Expected prompts and four unlabeled alternatives")
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        forward,encode,option,generate,info = load(key,mx)
        outputs = []
        for i,row in enumerate(rows,1):
            if planner(CAP).check().max_tokens<CAP:
                raise ValueError("Insufficient generation budget")
            prompt = row["prompt"]
            answer = generate(prompt)
            choices = [option(s) for s in row["choices"]]
            scores,rank = likelihood(mx,forward,encode(prompt),choices)
            control,_ = likelihood(mx,forward,encode(row["control"]),choices)
            outputs.append(dict(index=i,answer=answer,scores=scores,rank=rank,control=control,
                                lengths=list(map(len,choices))))
            if i%40==0:
                print(key,i,"of",len(rows),file=sys.stderr,flush=True)
        return dict(model=key,identity=info,rows=outputs)


if __name__=="__main__":
    json.dump(run(sys.argv[1],json.load(sys.stdin)),sys.stdout,allow_nan=False)
