"""Matched continuation. All persistent training artifacts remain local."""
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from evals import nano39 as prior
from model.nano39.train import prepare, train, learning, digest, Planner, model_session

ROOT = prepare.BASE/"experiment40"
HERE = Path(__file__).parent
SIZES = {"75":74986116, "150":150188676}


def build(size):
    import mlx.core as mx
    from model.nano38.network import Language
    net = prior.load()
    model = Language("full",net.base)
    mx.random.seed(4001)
    if size=="150":
        # Preserve both halves of the SwiGLU layout. New units initially contribute zero.
        for layer in model.core.layers:
            left,right = mx.split(layer.gate.weight,2,axis=0)
            extra = mx.random.uniform(-640**-.5,640**-.5,(2,3264,640))
            layer.gate.weight = mx.concatenate([left,extra[0],right,extra[1]])
            layer.down.weight = mx.concatenate([layer.down.weight,mx.zeros((640,3264))],axis=1)
    if model.count()!=SIZES[size]:
        raise ValueError(model.count())
    return model,net


def stamp():
    return dict(parent=prior.verify()["weights"],data=digest(prepare.DATA),
                files=prepare.files([Path(__file__),HERE/"PLAN.md",prior.REPORT,
                    Path(prior.__file__),Path(learning.__file__),Path(train.__file__),
                    Path(train.optimizer.__file__),prepare.HERE/"network.py",prepare.PIN]))


def run(size):
    import mlx.core as mx
    path = ROOT/size
    path.mkdir(parents=True,exist_ok=True,mode=0o700)
    report = HERE/(size+".json")
    if report.exists():
        raise FileExistsError(report)
    identity = stamp()
    data = prepare.load()
    rows = data["train"]
    order = learning.schedule(rows)
    planner = Planner("eco")
    with model_session("training",planner=planner):
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(12*1024**3)
        mx.set_cache_limit(512*1024**2)
        model,net = build(size)
        before,guard = train.measure(mx,planner,model,data)
        expected = json.loads(prior.REPORT.read_text())["after"]
        print(size,before,flush=True)
        if before["digest"]!=expected["digest"] or abs(before["loss"]-expected["loss"])>1e-5:
            raise ValueError("Different starting model")
        model.train()
        step,opt = train.optimizer.fit_step(mx,SimpleNamespace(update=model))
        mx.eval(model.parameters(),opt.state)
        mx.reset_peak_memory()
        start = perf_counter()
        losses = []
        total = answers = 0
        for i,(width,indices) in enumerate(order,1):
            if i%12==1:
                planner.before_load()
            x,w,n,m = learning.batch(rows,width,indices)
            rate = learning.rate(i,len(order))/3
            loss,norm = step(mx.array(rate,mx.float32),mx.array(x),mx.array(w))
            mx.eval(loss,norm,model.parameters(),opt.state)
            if not math.isfinite(loss.item()+norm.item()):
                raise ValueError("Nonfinite update")
            losses.append(loss.item())
            total += n
            answers += m
            if i%100==0 or i in (1,10,len(order)):
                print(size,i,total,round(losses[-1],3),round(perf_counter()-start),flush=True)
        elapsed = perf_counter()-start
        peak = mx.get_peak_memory()
        train.validate_budget(dict(targets=total,answer_targets=answers))
        if total!=5000382 or opt.step.item()!=len(order):
            raise ValueError("Incomplete schedule")
        weights = path/"model.safetensors"
        if weights.exists():
            raise FileExistsError(weights)
        model.save(weights)
        model.restore(weights)
        after,current = train.measure(mx,planner,model,data,guard)
        if identity!=stamp():
            raise ValueError("Inputs changed")
        train.save(report,dict(identity=identity,parameters=model.count(),steps=len(order),
                   targets=total,answer_targets=answers,order=train.public.digest(order),
                   losses=train.public.digest(losses),weights=digest(weights),seconds=elapsed,
                   peak=peak,before=before,after=after,lost=sorted(guard-current)))
        print(size,after,flush=True)


if __name__=="__main__":
    import sys
    run(sys.argv[1])
