"""Train a listwise ranker on verified counterfactual pairs only."""
import random
import time
from pathlib import Path
import numpy as np
from model.nano42.train import p,train,digest
from model.nano42.runtime import Candidate,read
from .binding import parse,render,correct,features

HERE = Path(__file__).parent
ROOT = p.BASE/"experiment44"
PIN = HERE/"seal.json"
FIT = HERE/"fit.json"


def dataset():
    rng = random.Random(440)
    screen = p.Filter(p.reserved(p.material.read(),p.natural.load()["articles"]))
    seen = set()
    records = []
    while len(records)<8192:
        domain,fields = rng.choice([
            ("stock","crates boxes bags pallets units"),
            ("graphic","pixels layers frames shapes lines"),
            ("trip","passengers stops tickets miles routes"),
            ("booking","beds guests rooms nights adults"),
            ("geometry","height width depth radius length")])
        keys = rng.sample(fields.split(),rng.choice([2,2,3,4]))
        values = dict(zip(keys,rng.sample(range(-120,121),len(keys))))
        if domain!="geometry":
            values = dict(zip(keys,rng.sample(range(1,241),len(keys))))
        changed = rng.choice(keys)
        other = dict(values)
        other[changed] = rng.choice([v for v in range(1,100) if v not in values.values()])
        order = list(keys)
        rng.shuffle(order)
        name = "record_"+domain
        sig = name+"("+", ".join(k+": int" for k in keys)+")"
        facts = [rng.choice(["{k} = {n}","{n} {k}","{k} of {n}","{k} set to {n}",
                             "{k} is {n}","{k}: {n}"]) for _ in keys]
        instruction = "Give the Python keyword call for "+sig+"."
        template = rng.choice(["Use {}. "+instruction,instruction+"\nInputs: {}."])
        pair = []
        for mapping in (values,other):
            q = template.format(" and ".join(t.format(k=k,n=mapping[k]) for k,t in zip(order,facts)))
            a = render(name,mapping)
            if q in seen or screen.matches(q) or screen.matches(a):
                break
            fn,slots,body,nums = parse(q)
            if (fn!=name or slots!=keys or [int(n[0]) for n in nums]!=[mapping[k] for k in order]
                    or not correct(a,name,mapping)):
                raise ValueError("Binding mismatch")
            pair.append((q,a,tuple(order.index(k) for k in keys)))
        if len(pair)==2:
            seen.update(q for q,_,_ in pair)
            records.extend(pair)
    return records


def fit(records):
    # Padded permutation batches, with non-candidates masked before softmax.
    x = np.zeros((len(records),24,10))
    mask = np.full(x.shape[:2],-np.inf)
    target = []
    for i,(q,_,truth) in enumerate(records):
        _,keys,body,nums = parse(q)
        perms,f = features(keys,body,nums)
        x[i,:len(f)] = f
        mask[i,:len(f)] = 0
        target.append(perms.index(truth))
    weights = np.zeros(10)
    rng = np.random.default_rng(44)
    for _ in range(6):
        for ix in rng.permutation(len(x)).reshape(-1,128):
            batch = x[ix]
            logits = batch@weights+mask[ix]
            probs = np.exp(logits-logits.max(axis=1,keepdims=True))
            probs /= probs.sum(axis=1,keepdims=True)
            probs[np.arange(len(ix)),np.asarray(target)[ix]] -= 1
            weights -= .4*(np.einsum("ij,ijk->k",probs,batch)/len(ix)+.001*weights)
    return weights.tolist()


def identity(records):
    return dict(parent=Candidate().verify(),examples=train.public.digest(records),
                files=p.files([HERE/"binding.py",HERE/"train.py",p.ROOT/"evals/nano44.py"]))


if __name__=="__main__":
    data = dataset()
    if FIT.exists() or identity(data)!=read(PIN)["identity"]:
        raise ValueError("Changed training inputs or fit already exists")
    start = time.monotonic()
    weights = fit(data)
    train.save(FIT,dict(weights=weights,seconds=time.monotonic()-start,seal=digest(PIN),records=len(data)))
