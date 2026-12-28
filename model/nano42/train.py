"""Frozen 4.1 teacher, single pass, fixed schedule."""
import math
import random
from pathlib import Path
from model.nano41.train import dataset, learning, worker, train, digest, PIN
from evals.nano41 import Pilot
from .data import p,rows

ROOT = p.BASE/"experiment42"
HERE = Path(__file__).parent
FIT = HERE/"fit.json"
WEIGHTS = ROOT/"calls.safetensors"


def run():
    if FIT.exists() or WEIGHTS.exists():
        raise FileExistsError("Keep the first fit")
    ROOT.mkdir(exist_ok=True)
    pairs = list(rows())
    tasks = list(p.encoding.encode_pairs(p.Tokenizer(),pairs))
    if len(tasks)!=8192:
        raise ValueError(len(tasks))
    replay = [r for r in dataset() if len(r)<=129 and p.ASSISTANT in r]
    rng = random.Random(42)
    order = learning.schedule(tasks)
    print("ready",len(order),len(replay))
    with worker.model_session("training",planner=worker.Planner("eco")):
        from .network import mx,Language,attach,trainer
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(9*1024**3)
        mx.set_cache_limit(512*1024**2)
        teacher = Language("full",Pilot().load().base)
        teacher.eval()
        model = attach(Pilot().load())
        step,opt = trainer(model)
        curve = []
        conflicts = answers = rehearsal = 0
        for i,(width,indices) in enumerate(order,1):
            x,w,_,n = learning.batch(tasks,width,indices)
            y,k,_,m = learning.batch(replay,128,rng.sample(range(len(replay)),3))
            y = mx.array(y)
            ref = teacher.probabilities(y[:,:-1],y[:,1:])
            mx.eval(ref)
            lr = .0015*min(1,i/32)*(.55+.45*math.cos(math.pi*i/len(order)))
            loss,cross,norm = step(mx.array(x),mx.array(w>1),y,mx.array(k>1),ref,mx.array(lr))
            mx.eval(model.parameters(),opt.state,loss,cross,norm)
            if not all(math.isfinite(v.item()) for v in (loss,cross,norm)):
                raise ValueError(i)
            conflicts += int(cross.item()<0)
            answers += n
            rehearsal += m
            curve.append(loss.item())
            if i%50==0 or i==1:
                print(i,sum(curve[-50:])/min(50,i),conflicts)
        model.save(WEIGHTS)
        train.save(FIT,dict(parent=Pilot().verify(),weights=digest(WEIGHTS),parameters=model.count(),
                   data=train.public.digest(pairs),records=len(tasks),answers=answers,rehearsal=rehearsal,
                   steps=len(order),conflicts=conflicts,first=curve[0],last50=sum(curve[-50:])/50,
                   files=p.files([HERE/f for f in ("network.py","train.py","data.py","check.py")]+[PIN])))


if __name__=="__main__":
    run()
