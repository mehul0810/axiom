"""One-pass causal or answer-only updates with an auditable, matched schedule."""
import time
import numpy as np

from model.nano.tokenizer import ASSISTANT, BOS
from model.nano_lab import budget,engine
from model.nano_lab.encoding import encode_pairs


def batch(seqs,causal):
    width = 32*((max(map(len,seqs))+31)//32)
    x = np.full((len(seqs),width),BOS,dtype=np.int32)
    for i,row in enumerate(seqs):
        x[i,:len(row)] = row
    if causal:
        return x,(x[:,1:]!=BOS).astype(np.float32)
    return x,engine.labels(x)


def phase(fit,planner,tok,name,rows,*,seed,size,rate,causal=False,labels=None):
    from model.nano.engine import rate as schedule_rate
    seqs = rows if causal else list(encode_pairs(tok,((q,a) for _,q,a in rows)))
    if labels is None:
        labels = [[-1]*3]*len(rows)
    if len(labels)!=len(rows) or any(len(r)>2048 for r in seqs):
        raise ValueError("Truncated or unmatched phase")
    targets = sum(len(r)-1 if causal else len(r)-1-r.tolist().index(ASSISTANT) for r in seqs)
    schedule = list(budget.schedule(list(map(len,seqs)),batch=size,epochs=1,seed=seed))
    before = fit.opt.step.item()
    total = positions = 0
    start = time.monotonic()
    for step,(_,group) in enumerate(schedule):
        if step%16==0:
            planner.before_load()
        x,mask = batch([seqs[i] for i in group],causal)
        lr = rate*schedule_rate(step,len(schedule))/.0005
        loss = fit.step(x,mask,[labels[i] for i in group],lr)
        total += int(mask.sum())
        positions += x.size
        if step%80==0:
            print(name,step+1,"of",len(schedule),total,"targets",round(loss,4),flush=True)
    if fit.opt.step.item()-before!=len(schedule) or total!=targets:
        raise ValueError("Incomplete phase")
    return dict(seed=seed,batch=size,rate=rate,steps=len(schedule),rows=len(rows),
                targets=total,padded=positions,seconds=time.monotonic()-start)


def decisions(base,layer,planner,rows):
    """Evaluate both logits on exactly the same labeled tokens, including EOS."""
    import mlx.core as mx
    import mlx.nn as nn
    values = []
    for i in range(0,len(rows),16):
        if i%128==0:
            planner.before_load()
        block = rows[i:i+16]
        seqs = [r[-1] for r in block]
        x,mask = batch(seqs,False)
        which,where = np.nonzero(mask)
        ids = np.asarray([r[0] for r in block])[which]
        ix = mx.array(which.astype(np.int32)),mx.array(where.astype(np.int32))
        y = mx.array(x[which,where+1])
        h,_ = base.hidden(mx.array(x[:,:-1]))
        u,_ = layer(h,None)
        samples = []
        for states in (h,u):
            logits = (states[ix]@base.embed.weight.T).astype(mx.float32)
            samples.append((logits.argmax(-1),mx.softmax(logits,axis=-1).max(-1),
                            nn.losses.cross_entropy(logits,y)))
        mx.eval(samples)
        values.append((ids,np.array(y),*(np.array(t) for r in samples for t in r)))
    return tuple(map(np.concatenate,zip(*values,strict=True)))


def summarize(values,margin):
    ids,y,a,p,old,b,q,new = values
    if not np.isfinite(old+new+p+q).all():
        raise ValueError("Nonfinite predictions")
    use = np.zeros_like(p,dtype=bool) if margin is None else ((a==b)|(q-p>margin))
    hits = set(ids.tolist())-set(ids[np.where(use,b,a)!=y].tolist())
    return hits,float(np.where(use,new,old).mean()),int(np.count_nonzero(use&(a!=b)))
