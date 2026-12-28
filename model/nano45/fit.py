"""One fixed answer-only adaptation of the 4.2 general-language path."""
import math
import random
import time
from pathlib import Path
from model.nano42.train import Pilot,dataset,learning,worker,train,digest,PIN
from model.nano42.runtime import Candidate,read
from .data import p,lessons

ROOT = p.BASE/"experiment45"
HERE = Path(__file__).parent
SEAL = HERE/"seal.json"
FIT = HERE/"fit.json"
WEIGHTS = ROOT/"language.safetensors"


def identity(pairs):
    return dict(parent=Candidate().verify(),data=train.public.digest(pairs),
                files=p.files([HERE/"fit.py",HERE/"data.py",HERE/"runtime.py",PIN,
                               p.ROOT/"model/nano42/network.py",p.ROOT/"evals/nano45.py"]))


def fit():
    pairs = lessons()
    if FIT.exists() or WEIGHTS.exists() or identity(pairs)!=read(SEAL)["identity"]:
        raise ValueError("Existing study or changed data")
    rows = list(p.encoding.encode_pairs(p.Tokenizer(),pairs))
    if len(set(map(tuple,rows)))!=16384:
        raise ValueError("Incomplete or duplicate examples")
    replay = [r for r in dataset() if len(r)<=129 and p.ASSISTANT in r]
    order = learning.schedule(rows)
    rng = random.Random(45)
    with worker.model_session("training",planner=worker.Planner("eco")):
        from model.nano42.network import mx,Language,attach,trainer
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(9*1024**3)
        mx.set_cache_limit(512*1024**2)
        mx.reset_peak_memory()
        teacher = Language("full",Pilot().load().base)
        teacher.eval()
        model = attach(Pilot().load())
        step,opt = trainer(model)
        total = answers = conflicts = rehearsal = 0
        losses = []
        start = time.monotonic()
        for i,(width,idx) in enumerate(order,1):
            x,w,n,m = learning.batch(rows,width,idx)
            y,k,_,r = learning.batch(replay,128,rng.sample(range(len(replay)),4))
            y = mx.array(y)
            ref = teacher.probabilities(y[:,:-1],y[:,1:])
            mx.eval(ref)
            lr = .0012*min(1,i/32)*(.55+.45*math.cos(math.pi*i/len(order)))
            loss,cross,norm = step(mx.array(x),mx.array(w>1),y,mx.array(k>1),ref,mx.array(lr))
            mx.eval(model.parameters(),opt.state,loss,cross,norm)
            if not all(math.isfinite(t.item()) for t in (loss,cross,norm)):
                raise ValueError(i)
            total += n
            answers += m
            rehearsal += r
            conflicts += int(cross.item()<0)
            losses.append(loss.item())
            if i%50==0:
                print(i,len(order),sum(losses[-50:])/50)
        elapsed = time.monotonic()-start
        model.save(WEIGHTS)
        train.save(FIT,dict(seal=digest(SEAL),weights=digest(WEIGHTS),steps=len(order),
                   parameters=model.count(),records=len(rows),tokens=total,answers=answers,
                   rehearsal=rehearsal,conflicts=conflicts,seconds=elapsed,peak=mx.get_peak_memory(),
                   losses=train.public.digest(losses)))


if __name__=="__main__":
    fit()
