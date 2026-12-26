"""Seal first answers and prior-skill evidence before decoding any grades."""
import json
import math
from pathlib import Path

from axiom_resources import Planner,model_session
from evals import nano28_controls as controls, nano28_worker as worker, public, public_worker
from evals.nano12_controls import protocol,save
from model.nano11.sources import digest,normal
from model.nano27 import runtime as parent
from model.nano28 import prepare,runtime

PINS = Path(__file__).with_name("nano28_first.json")
CACHE,QWEN,prev = controls.CACHE,controls.QWEN,controls.previous
CANDIDATES = worker.KEY,worker.RAW
MODELS = (*controls.BASES,*CANDIDATES)
old = prev.old


def packets():
    tasks = dict(old.public_set.packets(),**{k:controls.cases(k) for k in controls.SAMPLES})
    cases = [c for group in tasks.values() for c in group]
    if (len(cases)!=383 or len({c["id"] for c in cases})!=383
            or len({normal(c["prompt"]) for c in cases})!=383):
        raise ValueError("Incomplete comparison")
    return tasks,cases


def history():
    historical = old.history.packet(old.history.inputs())
    recent = old.history.packet(dict(old.controls.packets(),
        repeat=prev.controls.repeat.confirm26.cases(),check=prev.controls.check.freshguard26.cases()))
    last = [("nano27",c) for c in controls.past()]
    if list(map(len,(historical,recent,last)))!=[6029,600,420]:
        raise ValueError("Incomplete replay")
    return historical+recent+last


def identity(tasks,cases,packet):
    runtime.verify()
    for name in controls.SAMPLES:
        controls.verify(name)
    paths = [Path(__file__),runtime.PIN,prev.PINS,old.PINS,Path(old.history.__file__),
             Path(old.old.retention.raw.__file__),Path(worker.__file__),Path(controls.__file__),
             *(controls.pin(k) for k in controls.SAMPLES)]
    return dict(tasks=public.digest(tasks),protocol=protocol(cases),history=public.digest(packet),
                files=prepare.prior.old.files(paths))


def loss(mx,nn,net,texts,planner):
    values = []
    for row in texts:
        planner.before_load()
        x = mx.array(row[None,:],dtype=mx.int32)
        logits = net(x[:,:-1])[0].astype(mx.float32)
        nll = nn.losses.cross_entropy(logits,x[:,1:]).sum().item()
        if not math.isfinite(nll):
            raise ValueError("Invalid held-out loss")
        values.append(nll)
    return values


def retention():
    groups = old.raw_rows()
    prose = prepare.encode_prose(prepare.read()[2],worker.nano.Tokenizer())
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        import mlx.nn as nn
        mx.set_default_device(mx.gpu)
        net = runtime.load(raw=True)
        hits = {k:sorted(old.old.retention.raw.measure(mx,net,v,planner)) for k,v in groups.items()}
        return dict(hits=hits,lengths=[len(row)-1 for row in prose],
                    before=loss(mx,nn,parent.load(raw=True),prose,planner),
                    after=loss(mx,nn,net,prose,planner))


def read(collect=False):
    if collect and PINS.exists():
        raise FileExistsError(PINS)
    tasks,cases = packets()
    packet = history()
    stamp = identity(tasks,cases,packet)
    pins = dict(identity=stamp,runs={}) if collect else json.loads(PINS.read_text())
    if pins["identity"]!=stamp:
        raise ValueError("Changed evaluation inputs")

    def once(name,fn):
        path = CACHE/(name+".json")
        if collect:
            if not path.exists():
                print("Collecting",name,flush=True)
                save(path,dict(identity=stamp,run=fn()))
            pins["runs"][name]=digest(path)
        record = json.loads(public_worker.verified(path,pins["runs"][name]))
        if record["identity"]!=stamp:
            raise ValueError("Changed run identity")
        return record["run"]

    candidate = once("candidate",lambda:controls.runner.invoke(worker,cases,"candidate"))
    if set(candidate)!=set(CANDIDATES):
        raise ValueError("Wrong candidates")
    for key in CANDIDATES:
        controls.validate(cases,candidate[key],key)
    prior = once("history",lambda:controls.runner.invoke(worker,[c for _,c in packet],"history"))
    raw = once("retention",retention)
    if stamp!=identity(tasks,cases,packet):
        raise ValueError("Model or test changed during collection")
    if collect:
        save(PINS,pins)
    return tasks,candidate,packet,prior,raw


if __name__=="__main__":
    read(collect=True)
    print("First answers sealed",digest(PINS))
