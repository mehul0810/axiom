"""Seal the standalone 2.9 first responses, with identical 2.8 tasks and prior hits."""
import json
from pathlib import Path

from axiom_resources import Planner,model_session
from evals import nano28_collect as prior,nano29_controls as controls,nano29_worker as worker
from evals import nano29_refs as refs, public, public_worker
from evals.nano12_controls import protocol,save
from model.nano11.sources import digest
from model.nano29 import prepare,runtime

PINS = refs.HERE/"nano29_first.json"
BASE,KEY,PEERS,QWEN = worker.RAW,worker.KEY,refs.PEERS,refs.QWEN
MODELS = (BASE,KEY,*PEERS,QWEN)


def packets():
    tasks,_ = prior.packets()
    new,_ = controls.verify()
    public_tasks = {k:tasks[k] for k in refs.OLD.PUBLIC}
    all_groups = dict(**public_tasks,**new,old_fresh=tasks["fresh"],old_confirm=tasks["confirm"],
                      old_transfer=controls.extra.transfer())
    rows = [r for group in all_groups.values() for r in group]
    if len(rows)!=663 or len({c["id"] for c in rows})!=663:
        raise ValueError("Unmatched tasks")
    return all_groups,rows


def reference(tasks):
    previous,candidates,_,_,raw = prior.read()
    arms = {k:{} for k in MODELS}
    archived = {k if k in refs.OLD.PUBLIC else "old_"+k:v for k,v in previous.items()}
    groups = {k:tasks[k] for k in controls.SAMPLES}
    public_tasks = {k:tasks[k] for k in refs.OLD.PUBLIC}
    if public.digest(archived)!=public.digest({k:tasks[k] for k in archived}):
        raise ValueError("Earlier packets changed")
    def add(key,items,arm):
        rows = [c for v in items.values() for c in v]
        refs.previous.validate(rows,arm,key)
        refs.OLD.partition(arms,items,{key:arm},[key])

    add(BASE,archived,candidates[BASE])
    add(BASE,dict(**groups,old_transfer=tasks["old_transfer"]),controls.baseline(BASE))
    arms[QWEN].update(refs.OLD.qwen(public_tasks))
    add(QWEN,groups,controls.baseline(QWEN))
    for key in PEERS:
        add(key,public_tasks,refs.reference(key,"public",[c for v in public_tasks.values() for c in v]))
        add(key,groups,controls.baseline(key))
    return arms,raw["hits"]


def retention():
    groups = refs.OLD.raw_rows()
    texts = prepare.prior.encode_prose(prepare.read()["text_test"],worker.nano.Tokenizer())
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        import mlx.nn as nn
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        net = runtime.load()
        hits = {k:sorted(refs.OLD.old.retention.raw.measure(mx,net,v,planner)) for k,v in groups.items()}
        return dict(after=hits,lengths=[len(r)-1 for r in texts],
                    original=prior.loss(mx,nn,net.base,texts,planner),
                    updated=prior.loss(mx,nn,net,texts,planner))


def identity(tasks,rows):
    runtime.verify()
    files = [Path(m.__file__) for m in (worker,refs,controls,prior,refs.previous.runner,
             refs.OLD.old.retention.raw,public,public_worker)]
    files.extend([Path(__file__),runtime.PIN,controls.PIN,prior.PINS,controls.extra.PINS,prepare.PIN])
    files.extend(refs.HERE/("nano29_"+key+".json") for key in (BASE,QWEN))
    files.extend(refs.HERE/("nano29_"+group+"-"+key+".json")
                 for group in ("independent","public") for key in PEERS)
    return dict(tasks=public.digest(tasks),protocol=protocol(rows),files=prepare.prior.prior.old.files(files))


def read(collect=False):
    if collect and PINS.exists():
        raise FileExistsError(PINS)
    tasks,rows = packets()
    stamp = identity(tasks,rows)
    pins = dict(identity=stamp,runs={}) if collect else json.loads(PINS.read_text())
    if stamp!=pins["identity"]:
        raise ValueError("Changed assessment")
    arms,before = reference(tasks)

    def once(name,fn):
        path = refs.CACHE/(name+".json")
        if collect:
            if not path.exists():
                print("Collect",name,flush=True)
                save(path,dict(identity=stamp,run=fn()))
            pins["runs"][name] = digest(path)
        data = json.loads(public_worker.verified(path,pins["runs"][name]))
        if stamp!=data["identity"]:
            raise ValueError("Changed sealed run")
        return data["run"]

    candidate = once("candidate",lambda:refs.previous.runner.invoke(worker,rows,KEY))
    refs.previous.validate(rows,candidate,KEY)
    refs.OLD.partition(arms,tasks,{KEY:candidate},[KEY])
    raw = dict(before=before,**once("retention",retention))
    if stamp!=identity(tasks,rows) or set(pins["runs"])!={"candidate","retention"}:
        raise ValueError("Changed assessment inputs")
    if collect:
        save(PINS,pins)
    return tasks,arms,raw


if __name__=="__main__":
    read(True)
    print("Sealed",digest(PINS))
