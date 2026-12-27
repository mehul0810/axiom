"""Seal 743 first responses and two historical checks for the development winner."""
import json
from pathlib import Path

from axiom_resources import Planner,model_session
from evals import nano29_followup as prior, reading_collect as study, reading_replay_worker as worker
from evals.nano12_controls import protocol,save
from evals.nano29_collect import refs,public,public_worker,prepare,digest
from model.nano_lab import reading_fit

PIN = study.data.HERE/"reading_replay.json"
RUN = study.data.RUN


def retention(key):
    rows = refs.OLD.raw_rows()
    texts = prepare.prior.encode_prose(prepare.read()["text_test"],worker.nano.Tokenizer())
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        import mlx.nn as nn
        mx.set_default_device(mx.gpu)
        net,_ = reading_fit.load(key)
        hits = {k:sorted(refs.OLD.old.retention.raw.measure(mx,net,v,planner)) for k,v in rows.items()}
        return dict(after=hits,lengths=[len(r)-1 for r in texts],
                    updated=prior.repeat.prior.loss(mx,nn,net,texts,planner))


def identity(key,rows):
    record = reading_fit.verify()
    paths = [Path(__file__),Path(worker.__file__),Path(study.__file__),study.PINS["training"],
             reading_fit.PIN,prior.repeat.PIN,prior.transfer.PINS,prior.REPORT,prior.CHECK,
             Path(refs.previous.runner.__file__),Path(refs.OLD.old.retention.raw.__file__),
             prepare.ROOT/"model/nano_lab/engine.py"]
    return dict(selected=key,weights=record["arms"][key]["weights"],
                files=prepare.prior.prior.old.files(paths),packet=protocol(rows),
                tasks=public.digest(rows))


def read(collect=False):
    if collect and PIN.exists():
        raise FileExistsError(PIN)
    key = study.run("training",quiet=True)["selected"]
    groups,rows = prior.repeat.original.packets()
    transfer = prior.transfer.cases()
    all_rows = rows+transfer
    if len(all_rows)!=743 or len({r["id"] for r in all_rows})!=743:
        raise ValueError("Unmatched historical replay")
    stamp = identity(key,all_rows)
    pin = dict(identity=stamp,runs={}) if collect else json.loads(PIN.read_text())
    if pin["identity"]!=stamp:
        raise ValueError("Historical checks changed")

    def once(name,fn):
        path = RUN/f"replay-{name}.json"
        if collect:
            if not path.exists():
                print("Collect",name,key,flush=True)
                save(path,dict(identity=stamp,run=fn()))
            pin["runs"][name] = digest(path)
        data = json.loads(public_worker.verified(path,pin["runs"][name]))
        if data["identity"]!=stamp:
            raise ValueError("Unmatched historical run")
        return data["run"]

    arm = once("generation",lambda:refs.previous.runner.invoke(worker,all_rows,key))
    refs.previous.validate(all_rows,arm,key)
    if arm["identity"]["weights"]!=stamp["weights"] or any(r["route"]!="language" for r in arm["cases"]):
        raise ValueError("Changed raw reference")
    parts = {key:{}}
    refs.OLD.partition(parts,dict(groups,transfer=transfer),{key:arm},[key])
    raw = once("retention",lambda:retention(key))
    if identity(key,all_rows)!=stamp or set(pin["runs"])!={"generation","retention"}:
        raise ValueError("Inputs changed during replay")
    if collect:
        save(PIN,pin)
    return key,parts[key],raw


if __name__=="__main__":
    read(True)
    print("Sealed",digest(PIN))
