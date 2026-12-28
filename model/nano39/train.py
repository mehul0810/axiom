"""One bounded continuation from 3.8. Stop on any lost base guard success."""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from axiom_resources import Planner, model_session
from model.nano38 import runtime, learning, train, prepare
from model.nano11.sources import digest
from . import Decoder, gate

REPORT = Path(__file__).with_name("pilot.json")


def curriculum(data):
    # Increase practice on the previously checked instructions and prior skills.
    rows, pos = [], 0
    for name, group in json.loads(prepare.PIN.read_text())["groups"].items():
        size = group["records"]
        if name in ("reading", "code", "reasoning", "rehearsal"):
            rows.extend(data["train"][pos:pos+512])
        pos += size
    if pos != len(data["train"]) or len(rows) != 2048:
        raise ValueError("Unexpected curriculum")
    return rows


def integrated(decoder, data):
    from model.nano.tokenizer import ASSISTANT
    import mlx.core as mx
    scores = {}
    for name in ("article", "guard"):
        rows = data[name]
        hits = set()
        for width, indices in learning.schedule(rows):
            x = learning.batch(rows,width,indices)[0]
            out,_ = decoder(mx.array(x[:,:-1]))
            flags = np.asarray(mx.argmax(out,axis=-1)) == x[:,1:]
            for i,ok in zip(indices,flags,strict=True):
                start = np.flatnonzero(rows[i]==ASSISTANT).item()
                if ok[start:len(rows[i])-1].all():
                    hits.add(i)
        scores[name] = hits
    return scores


def run():
    import mlx.core as mx
    from model.nano38.network import Language
    pin = runtime.verify()
    path = prepare.BASE/"experiment39"
    path.mkdir(exist_ok=True,mode=0o700)
    weights = path/"pilot.safetensors"
    if REPORT.exists():
        raise FileExistsError("Use an isolated experiment directory")
    data = prepare.load()
    rows = curriculum(data)
    planner = Planner("eco")
    with model_session("training",planner=planner):
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        mx.random.seed(3901)
        net = runtime.load()
        previous = integrated(net,data)
        model = Language("full",net.base)
        before,old = train.measure(mx,planner,model,data)
        print("Before", before,flush=True)
        expected = json.loads(train.PIN.read_text())["arms"]["full"]["after"]
        if before["digest"] != expected["digest"]:
            raise ValueError("Different 3.8 development baseline")
        model.train()
        step,opt = train.optimizer.fit_step(mx,SimpleNamespace(update=model))
        order = learning.schedule(rows)
        losses = []
        targets = 0
        for i,(width,indices) in enumerate(order,1):
            if i%12==1:
                planner.before_load()
            x,w,n,_ = learning.batch(rows,width,indices)
            loss,norm = step(mx.array(5e-6,mx.float32),mx.array(x),mx.array(w))
            mx.eval(loss,norm,model.parameters(),opt.state)
            if not math.isfinite(loss.item()+norm.item()):
                raise ValueError("Nonfinite training")
            losses.append(loss.item())
            targets += n
        import tempfile
        with tempfile.TemporaryDirectory(dir=path) as tmp:
            staged = Path(tmp)/"trained.safetensors"
            model.save(staged)
            if weights.exists():
                if digest(weights)!=digest(staged):
                    raise ValueError("Unmatched previous training attempt")
            else:
                weights.hardlink_to(staged)
        after,new = train.measure(mx,planner,model,data,old)
        candidate = Decoder(model.restore(weights),net.update,net.spec)
        current = integrated(candidate,data)
        controls = {k:dict(before=len(previous[k]),after=len(current[k]),
                           **gate(previous[k],current[k])) for k in previous}
        result = dict(parent=pin["weights"],weights=digest(weights),data=digest(prepare.DATA),
                      examples=len(rows),steps=len(order),targets=targets,
                      losses=train.public.digest(losses),before=before,after=after,
                      base=gate(old,new),integrated=controls)
        result["advance"] = result["base"]["advance"] and all(s["advance"] for s in controls.values())
        train.save(REPORT,result)
        print("Advance", result["advance"])


if __name__ == "__main__":
    run()
