"""Tokenization and teacher-forced copy attribution on prior numerical probes."""
from collections import Counter
from pathlib import Path
import numpy as np
from model.nano45.fit import Pilot,worker,read,ROOT,train,digest,SEAL
from model.nano45.data import p,WORDS
from model.nano38 import learning

OUT = Path(__file__).with_suffix(".json")


def tokenize(tok):
    groups = dict(words=WORDS,small=range(21),negative=range(-20,0),three=range(100,1000))
    def lengths(group):
        texts = [" "+str(v) for v in group]
        encoded = [tok.encode(s) for s in texts]
        if [tok.decode(a) for a in encoded]!=texts:
            raise ValueError("Tokenizer changed input")
        return dict(Counter(str(len(a)) for a in encoded))
    return {k:lengths(v) for k,v in groups.items()}


def measure(model,rows):
    import mlx.core as mx
    result = {}
    for w,idx in learning.schedule(rows):
        x,weights,_,_ = learning.batch(rows,w,idx)
        ids,y = mx.array(x[:,:-1]),mx.array(x[:,1:])
        h,_ = model.core.hidden(ids)
        z,cache = model.output.features(h,ids)
        table = model.core.embed.weight.astype(h.dtype)
        new,score,updated = model.correction.features(z,ids,table)
        gate = (mx.sigmoid(score)*mx.clip((score-4.)/4.,0.,1.))[...,0]

        def parts(head,state,memory):
            lm,copy = head.distributions(state,mx.arange(w)[None,:],memory,table)
            return mx.take_along_axis(lm,y[...,None],axis=-1)[...,0],(copy*(ids[:,None,:]==y[...,None])).sum(-1)
        gen,a = parts(model.output,z,cache)
        aux,b = parts(model.correction.output,new,updated[0])
        mass = a*(1-gate)+b*gate
        prob = gen*(1-gate)+aux*gate+mass
        if not mx.allclose(prob,model.probabilities(ids,y),atol=1e-5).item():
            raise ValueError("Target attribution mismatch")
        for j,i in enumerate(idx):
            k = np.flatnonzero(weights[j]>1)[0]
            group = "seen" if x[j,k+1] in x[j,:k+1] else "absent"
            result.setdefault(group,[]).append((float(prob[j,k].item()),float(mass[j,k].item())))
    return {k:dict(count=len(v),mean_probability=float(np.mean(v,axis=0)[0]),
                   mean_copy_mass=float(np.mean(v,axis=0)[1])) for k,v in result.items()}


if __name__=="__main__":
    tok = p.Tokenizer()
    if digest(ROOT/"blind.json")!=read(SEAL)["blind"]:
        raise ValueError("Old panel drift")
    tests = read(ROOT/"blind.json")
    rows = list(p.encoding.encode_pairs(tok,[(r["prompt"]," "+r["expected"]) for r in tests]))
    with worker.model_session("benchmark",planner=worker.Planner("eco")):
        from model.nano38.network import Language,mx
        mx.set_default_device(mx.gpu)
        model = Language("full",Pilot().load().base)
        model.eval()
        info = dict(lengths=tokenize(tok),first_token=measure(model,rows))
        print(info)
        if not OUT.exists():
            train.save(OUT,info)
