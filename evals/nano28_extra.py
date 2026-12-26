"""Standalone midpoint, additional historical controls and a separately sealed sample."""
import json
from pathlib import Path

from evals import nano28 as trial,nano28_extra_worker as worker,public,public_worker
from evals.nano12_controls import save,protocol,prompts
from evals.nano28_collect import old,controls,prepare,QWEN,worker as initial
from model.nano11.sources import digest,normal
from model.nano28 import bounded

CACHE = trial.collect.CACHE/"extra"
PINS = Path(__file__).with_name("nano28_extra_first.json")


def reader():
    bounded.verify()
    return bounded.Decoder(None,json.loads(bounded.runtime.PARAMS.read_text()))


def transfer():
    from evals import transfer28
    rows = transfer28.cases()
    if (len(rows)!=120 or len({r["id"] for r in rows})!=120 or len({r["pair"] for r in rows})!=60
            or len({normal(r["prompt"]) for r in rows})!=120
            or [r["task"] for r in rows]!=["extraction","calculation"]*60
            or any(c["section"]!="mixed" or c["suite"]!="instruction" or c["form"]!="literal"
                   or not c["expected"].isascii() or not c["expected"].isdigit() for c in rows)
            or any(a["pair"]!=b["pair"] or a["expected"]==b["expected"]
                   for a,b in zip(rows[::2],rows[1::2],strict=True))):
        raise ValueError("Invalid numerical transfer assessment")
    return rows


def screen(rows,data):
    pool,prose,test,numbers = data
    held = {normal(s) for group in pool.values() for _,q,a in group for s in (q,a)}
    held.update(normal(c["prompt"]) for k in controls.SAMPLES for c in controls.cases(k))
    held.update(normal(e["passage"]) for e in numbers)
    held.update(map(normal,prose+test))
    blocked = prepare.Filter(held)
    if any(blocked.matches(c["prompt"]) for c in rows):
        raise ValueError("Overlap with assessed or fitted rows")
    return dict(digest=public.digest(sorted(held)),prior=controls.screen("transfer",rows))


def raw(texts):
    groups = old.raw_rows()
    planner = worker.Planner("eco")
    with worker.model_session("benchmark",planner=planner):
        import mlx.core as mx
        import mlx.nn as nn
        mx.set_default_device(mx.gpu)
        net = bounded.load(mx,raw=True)
        hits = {k:sorted(old.old.retention.raw.measure(mx,net,v,planner)) for k,v in groups.items()}
        return dict(hits=hits,after=trial.collect.loss(mx,nn,net,texts,planner))


def identity(tasks,packet,rows):
    bounded.verify()
    paths = [Path(__file__),Path(worker.__file__),bounded.PIN,trial.collect.PINS,trial.REPORT,
             PINS.with_name("transfer28.py"),PINS.parent.parent/"test_transfer28.py"]
    return dict(tasks=public.digest(tasks),packet=public.digest(packet),transfer=public.digest(rows),
                protocol=protocol(rows),files=prepare.prior.old.files(paths))


def read(collect=False):
    if collect and PINS.exists():
        raise FileExistsError(PINS)
    tasks,_,packet,attempts,run = trial.collect.read()
    all_cases = [c for group in tasks.values() for c in group]
    rows = transfer()
    stamp = identity(tasks,packet,rows)
    data = prepare.read()
    if collect:
        CACHE.mkdir(mode=0o700,exist_ok=True)
        pins = dict(identity=stamp,runs={},screen=screen(rows,data))
    else:
        pins = json.loads(PINS.read_text())
    if stamp!=pins["identity"]:
        raise ValueError("Changed follow-up")

    def once(name,fn):
        path = CACHE/(name+".json")
        if collect:
            if not path.exists():
                print("Collecting",name,flush=True)
                save(path,dict(identity=stamp,run=fn()))
            pins["runs"][name]=digest(path)
        saved = json.loads(public_worker.verified(path,pins["runs"][name]))
        if saved["identity"]!=stamp:
            raise ValueError("Unmatched follow-up collection")
        return saved["run"]

    transfer_arms = once("transfer",lambda:controls.runner.invoke(worker,rows,"transfer"))
    if set(transfer_arms)!=set(trial.MODELS)-{QWEN}:
        raise ValueError("Wrong Nano comparison")
    for k,arm in transfer_arms.items():
        controls.validate(rows,arm,k)
    qwen = once(QWEN,lambda:public.infer(QWEN,prompts(rows)))
    ref = controls.runner.validate(QWEN,dict(packet=protocol(rows),run=qwen),rows)
    if ref["provenance"]!=controls.read("fresh")[QWEN]["provenance"]:
        raise ValueError("Different Qwen reference")
    transfer_arms[QWEN]=controls.validate(rows,ref,QWEN)
    middle = once("midpoint",lambda:controls.runner.invoke(worker,all_cases,"midpoint"))
    controls.validate(all_cases,middle[initial.RAW],initial.RAW)
    existing = {r["index"]:r for r in attempts}
    indices = [i for i,*_ in old.history.proposals([c for _,c in packet],reader())]
    missing = [i for i in indices if i not in existing]
    extra = once("history",lambda:controls.runner.invoke(worker,[packet[i][1] for i in missing],"history"))
    existing.update({i:dict(index=i,before=r) for i,r in zip(missing,extra,strict=True)})
    texts = prepare.encode_prose(data[2],worker.nano.Tokenizer())
    if run["lengths"]!=[len(row)-1 for row in texts]:
        raise ValueError("Changed held-out text")
    updated = once("retention",lambda:raw(texts))
    if set(updated)!={"hits","after"} or identity(tasks,packet,rows)!=stamp:
        raise ValueError("Changed inputs or incomplete retention")
    if collect:
        save(PINS,pins)
    return rows,transfer_arms,middle,[existing[i] for i in indices],dict(run,**updated)


if __name__=="__main__":
    read(True)
    print("Follow-up sealed",digest(PINS))
