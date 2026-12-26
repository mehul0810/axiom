"""Two budget-matched language fits with rehearsal and frozen-parent regularization."""
from importlib.metadata import version
import json
from pathlib import Path
from random import Random
import shutil
import tempfile
import time

from axiom_resources import Planner,model_session
from evals.nano12_controls import save
from evals.nano20_language import measure
from model.nano.data import ROOT
from model.nano.tokenizer import ASSISTANT,Tokenizer
from model.nano11.sources import digest
from model.nano16.language_data import masked
from model.nano18.train import validation
from model.nano19.train import rate,PEAK
from model.nano21 import runtime as base
from model.nano23 import runtime as parent
from model.nano_lab.encoding import encode_pairs
from . import prepare

SEED, BATCH, EPOCHS = 2501,32,2
RATES = dict(adapter=.0007,full=.000055)
SCALES = (.0625,.125,.25,.5,1.)
PIN = prepare.HERE/"fits.json"
FIT = prepare.RUN/"fit"
WEIGHTS = base.WEIGHTS


def identity():
    sha = parent.verify()["identity"]["parent"]
    if digest(base.EXPORT/WEIGHTS)!=sha:
        raise ValueError("Changed retained generator")
    paths = [Path(__file__),prepare.HERE/"network.py",prepare.DATA/"manifest.json",parent.PIN,
             ROOT/"evals/nano20_language.py"]
    paths.extend(ROOT/"model"/p for p in ("nano/model.py","nano15/protection.py","nano16/language_data.py",
                   "nano18/train.py","nano19/train.py","nano_lab/engine.py","nano_lab/encoding.py"))
    return dict(parent=sha,mlx=version("mlx"),seed=SEED,epochs=EPOCHS,batch=BATCH,rates=RATES,
                scales=list(SCALES),sources={str(p.relative_to(ROOT)):digest(p) for p in paths})


def batches(rows):
    rng = Random(SEED)
    for _ in range(EPOCHS):
        order = list(range(len(rows)))
        rng.shuffle(order)
        order.sort(key=lambda i:len(rows[i]))
        groups = [order[i:i+BATCH] for i in range(0,len(rows),BATCH)]
        rng.shuffle(groups)
        yield from groups


def fit(mx,planner,folder,arm,rows,reading_count):
    from mlx.utils import tree_flatten
    from .network import Trainer,fold
    trainer = Trainer(base.EXPORT/WEIGHTS,arm,SEED)
    net = trainer.net
    steps = list(batches(rows))
    start = time.monotonic()
    targets = 0
    for step,group in enumerate(steps,1):
        if step%16==1:
            planner.before_load()
        x,mask = masked([rows[i] for i in group])
        loss = trainer.step(x,mask,[i>=reading_count for i in group],
                            rate(step,len(steps))*RATES[arm]/PEAK)
        targets += int(mask.sum())
        if step==1 or step%80==0 or step==len(steps):
            print(arm,step,"of",len(steps),"loss",round(loss,4),"targets",targets,flush=True)
    elapsed = time.monotonic()-start
    if arm=="adapter":
        fold(net)
    old = dict(tree_flatten(trainer.teacher.parameters()))
    new = dict(tree_flatten(net.parameters()))
    if new.keys()!=old.keys() or not all(mx.isfinite(v).all().item() for v in new.values()):
        raise ValueError("Invalid weights")
    changed = {k for k,v in new.items() if not mx.array_equal(v,old[k]).item()}
    required = set(old) if arm=="full" else {
        f"layers.{i}.{k}.weight" for i in range(6,12) for k in ("out","down")}
    if changed!=required or trainer.opt.step.item()!=len(steps):
        raise ValueError("Unmatched training or unexpected parameter update")
    path = folder/(arm+".safetensors")
    net.save_weights(str(path))
    return dict(count=trainer.count,changed=len(changed),steps=len(steps),targets=targets,
                seconds=elapsed,sha256=digest(path))


def choose(trials):
    def priority(r):
        return (r["losses"]!=0,-sum(r["reading"]["exact"].values()),r["reading"]["loss"],
                r["losses"],r["scale"])
    return min(trials,key=priority)


def select(mx,nn,planner,tok,folder,pool):
    from model.nano.model import Decoder
    start = mx.load(str(base.EXPORT/WEIGHTS))
    guard = []
    for i,ids in enumerate(encode_pairs(tok,((q,a) for _,q,a in pool["guard"]))):
        seq = ids.tolist()
        guard.append((i,"guard",seq.index(ASSISTANT)+1,seq))
    guard.sort(key=lambda r:len(r[-1]))
    net = Decoder("fp16")
    net.load_weights(list(start.items()),strict=True)
    net.eval()
    original = measure(mx,net,guard,planner)
    before = dict(guard=len(original),reading=validation(mx,nn,net,pool["dev"],tok))
    trials = []
    def update(arm,scale):
        end = mx.load(str(folder/(arm+".safetensors")))
        net.load_weights([(k,a+(end[k]-a)*scale if scale!=1 else end[k])
                          for k,a in start.items()],strict=True)
        mx.eval(net.parameters())

    for arm in RATES:
        for scale in SCALES:
            planner.before_load()
            update(arm,scale)
            passed = measure(mx,net,guard,planner)
            metrics = validation(mx,nn,net,pool["dev"],tok)
            trials.append(dict(arm=arm,scale=scale,reading=metrics,
                               losses=len(original-passed),gains=len(passed-original)))
            print("dev",arm,scale,sum(metrics["exact"].values()),"lost",len(original-passed),flush=True)
    winner = choose(trials)
    update(winner["arm"],winner["scale"])
    net.save_weights(str(folder/WEIGHTS))
    return dict(before=before,trials=trials,selected=winner,weights=digest(folder/WEIGHTS))


def verify():
    pin = json.loads(PIN.read_text())
    _,manifest = prepare.read()
    counts = [manifest["inventory"][k] for k in ("reading","replay")]
    steps = EPOCHS*((sum(c["rows"] for c in counts)+BATCH-1)//BATCH)
    targets = EPOCHS*sum(c["targets"] for c in counts)
    if (pin["identity"]!=identity() or pin["data"]!=manifest or pin["weights"]!=digest(FIT/WEIGHTS)
            or pin["selected"]!=choose(pin["trials"]) or set(pin["arms"])!=set(RATES)
            or [(r["arm"],r["scale"]) for r in pin["trials"]]!=[(a,s) for a in RATES for s in SCALES]
            or any(row["targets"]!=targets or row["steps"]!=steps or
                   row["sha256"]!=digest(FIT/(arm+".safetensors")) for arm,row in pin["arms"].items())):
        raise ValueError("Changed fit or unmatched budgets")
    return pin


def main():
    if PIN.exists() or FIT.exists() or shutil.disk_usage(prepare.RUN).free<3*1024**3:
        raise RuntimeError("Existing run or insufficient free space")
    prepare.controls.read()
    stamp = identity()
    pool,manifest = prepare.read()
    planner,tok = Planner("eco"),Tokenizer()
    rows = list(encode_pairs(tok,((q,a) for _,q,a in pool["reading"]+pool["replay"])))
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as tmp:
        folder = Path(tmp)/"fit"
        folder.mkdir()
        with model_session("training",planner=planner):
            import mlx.core as mx
            import mlx.nn as nn
            mx.set_default_device(mx.gpu)
            arms = {k:fit(mx,planner,folder,k,rows,len(pool["reading"])) for k in RATES}
            metrics = select(mx,nn,planner,tok,folder,pool)
        if identity()!=stamp or prepare.read()[1]!=manifest:
            raise ValueError("Changed training inputs")
        folder.rename(FIT)
    save(PIN,dict(identity=stamp,data=manifest,arms=arms,**metrics))
    print("Selected",verify()["selected"])


if __name__=="__main__":
    main()
