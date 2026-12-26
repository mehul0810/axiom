"""Full 2.7 continuation on whole texts, then supervised numerical and language lessons."""
from importlib.metadata import version
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
from axiom_resources import Planner, model_session
from model.nano.tokenizer import Tokenizer, BOS
from model.nano11.sources import digest
from model.nano27 import runtime as parent, train as prior
from model.nano_lab import budget, storage
from model.nano_lab.encoding import encode_pairs
from . import prepare

FIT = prepare.RUN/"fit"
PIN = prepare.HERE/"fit.json"
MODEL = FIT/"language.safetensors"
GRID = (.03125, *prior.base.old.SCALES)
PHASES = {"text":dict(batch=12,seed=2804,epochs=1),"questions":dict(batch=32,seed=2805,epochs=1)}
RATES = {"text":1.5e-5,"questions":5e-5}


def identity():
    from evals import nano20_language
    from model.nano15 import protection
    inputs = prior.read()
    sources = [Path(__file__),prepare.PIN,prior.PIN,parent.PIN,Path(prior.__file__),
               Path(nano20_language.__file__),Path(protection.__file__),
               Path(prior.base.__file__),Path(prepare.__file__)]
    return dict(parent=inputs["weights"],files=prepare.prior.old.files(sources),
                phases=PHASES,rates=RATES,grid=list(GRID),mlx=version("mlx"))


def causal(batch):
    """Each document has its own context. Ignore BOS and padding as prediction targets."""
    width = 32*((max(map(len,batch))+31)//32)
    x = np.full((len(batch),width),BOS,dtype=np.int32)
    for i,row in enumerate(batch):
        x[i,:len(row)] = row
    return x,(x[:,1:]!=BOS).astype(np.float32)


def validate(mx,nn,planner,net,pool,baseline=None):
    from evals.nano20_language import measure
    tok = Tokenizer()
    correct = measure(mx,net,prior.base.dev_rows(tok,pool["dev"]),planner)
    guard = measure(mx,net,prior.base.dev_rows(tok,pool["guard"]),planner)
    ref = guard if baseline is None else baseline
    info = prior.base.validation(mx,nn,net,pool["dev"],tok)
    if len(correct)!=sum(info["exact"].values()) or not math.isfinite(info["loss"]):
        raise ValueError("Development mismatch")
    return dict(exact=len(correct),pairs=sum(i in correct and i+1 in correct
                for i in range(0,len(pool["dev"]),2)),guard=len(guard),losses=len(ref-guard),
                gains=len(guard-ref),by_kind=info["exact"],loss=info["loss"]),guard


def best(trials):
    if [r["scale"] for r in trials]!=list(GRID):
        raise ValueError("Incomplete selection")
    def priority(r):
        dev = r["dev"]
        return (dev["losses"]!=0, -dev["by_kind"]["compute"], -dev["pairs"],
                -dev["exact"],dev["losses"],dev["loss"])
    return min(trials,key=priority)


def update(mx,nn,planner,pool,prose,path):
    from model.nano25.network import Trainer
    tok = Tokenizer()
    turns = pool["train"]+pool["replay"]
    plan = budget.profile(turns,**PHASES["questions"])
    batches = dict(text=prepare.encode_prose(prose,tok),
                   questions=list(encode_pairs(tok,((q,a) for _,q,a in turns))))
    trainer = Trainer(parent.MODEL,"full",PHASES["text"]["seed"])
    original = prior.base.pretrain.state(mx,trainer.teacher)
    before,guard = validate(mx,nn,planner,trainer.teacher,pool)
    print("Initial",before,flush=True)
    report = {}
    mx.reset_peak_memory()
    for phase,rows in batches.items():
        schedule = list(budget.schedule(list(map(len,rows)),**PHASES[phase]))
        target = padded = 0
        start = time.monotonic()
        for step,(_,group) in enumerate(schedule,1):
            if step%16==1:
                planner.before_load()
            encode = causal if phase=="text" else prior.base.masked
            x,mask = encode([rows[i] for i in group])
            rehearsal = [phase=="questions" and i>=len(pool["train"]) for i in group]
            rate = prior.base.rate(step,len(schedule))*RATES[phase]/prior.base.PEAK
            loss = trainer.step(x,mask,rehearsal,rate)
            padded += x.size
            target += int(mask.sum())
            if step==1 or step%60==0:
                print(phase,step,"of",len(schedule),target,"targets",round(loss,4),flush=True)
        seconds = time.monotonic()-start
        if phase=="text" and target!=sum(len(r)-1 for r in rows):
            raise ValueError("Invalid causal targets")
        if phase=="questions" and (target!=plan["targets"] or padded!=plan["padded_positions"]
                                  or len(schedule)!=plan["steps"]):
            raise ValueError("Invalid question schedule")
        report[phase]=dict(rows=len(rows),targets=target,steps=len(schedule),seconds=seconds,
                           positions=sum(map(len,rows)),padded=padded)
    if trainer.opt.step.item()!=sum(p["steps"] for p in report.values()):
        raise ValueError("Incomplete optimizer")
    sha = prior.base.pretrain.checkpoint(mx,trainer.net,original,path)
    return dict(before=before,run=report,parameters=trainer.count,peak=mx.get_peak_memory(),full=sha),guard


def select(mx,nn,planner,pool,path,guard,out):
    from model.nano.model import Decoder
    left,right = mx.load(str(parent.MODEL)),mx.load(str(path))
    if left.keys()!=right.keys():
        raise ValueError("Model tensors changed")
    net = Decoder("fp16")
    net.eval()
    def interpolate(scale):
        net.load_weights([(k,a+(right[k]-a)*scale if scale!=1 else right[k])
                          for k,a in left.items()],strict=True)
        mx.eval(net.parameters())
    trials = []
    for scale in GRID:
        planner.before_load()
        interpolate(scale)
        dev,_ = validate(mx,nn,planner,net,pool,guard)
        trials.append(dict(scale=scale,dev=dev))
        print(scale,dev,flush=True)
    winner = best(trials)
    interpolate(winner["scale"])
    net.save_weights(str(out))
    return dict(best=winner,trials=trials,weights=digest(out))


def read():
    record = json.loads(PIN.read_text())
    if (identity()!=record["identity"] or record["weights"]!=digest(MODEL)
            or record!=json.loads((FIT/"record.json").read_text()) or best(record["trials"])!=record["best"]):
        raise ValueError("Different training run")
    return record


def main():
    if PIN.exists() or FIT.exists():
        raise FileExistsError(FIT)
    stamp = identity()
    pool,prose,_,_ = prepare.read()
    storage.require_space(prepare.RUN,2*parent.MODEL.stat().st_size)
    planner = Planner("eco")
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as folder:
        stage = Path(folder)/"selected"
        stage.mkdir()
        full = Path(folder)/"update.safetensors"
        with model_session("training",planner=planner):
            import mlx.core as mx
            import mlx.nn as nn
            mx.set_default_device(mx.gpu)
            report,guard = update(mx,nn,planner,pool,prose,full)
            storage.require_space(prepare.RUN,parent.MODEL.stat().st_size)
            selection = select(mx,nn,planner,pool,full,guard,stage/MODEL.name)
        if identity()!=stamp or selection["weights"]==stamp["parent"]:
            raise ValueError("Changed training inputs or unchanged weights")
        record = dict(identity=stamp,**report,**selection)
        (stage/"record.json").write_text(json.dumps(record))
        stage.rename(FIT)
    prepare.save(PIN,record)
    read()


if __name__=="__main__":
    main()
