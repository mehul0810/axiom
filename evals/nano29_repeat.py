"""Re-evaluate the constrained model, preserving every earlier result."""
import json
from pathlib import Path

from axiom_resources import Planner,model_session
from evals import nano29_collect as original, nano29_stop_worker as worker
from evals.nano29_collect import refs,prior,protocol,public,public_worker,save,digest,prepare
from model.nano29 import separate

PIN = refs.HERE/"nano29_repeat.json"


def retention():
    rows = refs.OLD.raw_rows()
    texts = prepare.prior.encode_prose(prepare.read()["text_test"],worker.nano.Tokenizer())
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        import mlx.nn as nn
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        net = separate.load()
        return dict(after={k:sorted(refs.OLD.old.retention.raw.measure(mx,net,v,planner)) for k,v in rows.items()},
                    lengths=[len(row)-1 for row in texts],updated=prior.loss(mx,nn,net.complete,texts,planner))


def stamp(rows):
    separate.verify()
    return dict(tasks=public.digest(rows),packet=protocol(rows),files=prepare.prior.prior.old.files([
                Path(__file__),Path(worker.__file__),separate.PIN,original.PINS,Path(original.__file__)]))


def read(collect=False):
    _,rows = original.packets()
    identity = stamp(rows)
    if collect and PIN.exists():
        raise FileExistsError(PIN)
    pin = dict(identity=identity,runs={}) if collect else json.loads(PIN.read_text())
    if pin["identity"]!=identity:
        raise ValueError("Unmatched regression packets")

    def once(k,fn):
        path = refs.CACHE/("repeat-"+k+".json")
        if collect:
            if not path.exists():
                print("Collect",k,flush=True)
                save(path,dict(identity=identity,run=fn()))
            pin["runs"][k]=digest(path)
        data = json.loads(public_worker.verified(path,pin["runs"][k]))
        if data["identity"]!=identity:
            raise ValueError("Unmatched responses")
        return data["run"]

    arm = once("responses",lambda:refs.previous.runner.invoke(worker,rows,worker.KEY))
    refs.previous.validate(rows,arm,worker.KEY)
    raw = once("retention",retention)
    if stamp(rows)!=identity:
        raise ValueError("Changed inputs")
    if collect:
        save(PIN,pin)
    return arm,raw


if __name__=="__main__":
    read(True)
    print("Sealed",digest(PIN))
