"""Collect first answers once on the frozen comparison. No scoring in this module."""
import json
from pathlib import Path

from axiom_resources import Planner, model_session
from evals import confirm27, nano27_controls as controls, nano27_worker as worker
from evals import nano26_collect as old, public, public_worker
from evals.nano12_controls import prompts, protocol, save
from model.nano11.sources import digest, normal
from model.nano27 import prepare, runtime, diagnostics

PINS = Path(__file__).with_name("nano27_first.json")
CACHE, QWEN = controls.CACHE, controls.QWEN
CANDIDATES = (worker.KEY,worker.STRICT,worker.RAW)
MODELS = (worker.BASE,worker.OLD,QWEN,*CANDIDATES)


def packets():
    fresh, extra = controls.cases(), confirm27.cases()
    if (len(extra)!=100 or len({c["pair"] for c in extra})!=50
            or [c["task"] for c in extra]!=["extraction","calculation"]*30+["language"]*40
            or sum(c["expected"]=="unknown" for c in extra)!=4
            or any(c["form"]!="literal" or c["suite"]!="instruction" or not c["expected"] for c in extra)
            or any(a["pair"]!=b["pair"] or a["expected"]==b["expected"]
                   for a,b in zip(extra[::2],extra[1::2],strict=True))):
        raise ValueError("Incomplete confirmation")
    tasks = dict(old.public_set.packets(),fresh=fresh,confirm=extra)
    flat = [c for rows in tasks.values() for c in rows]
    if len(flat)!=443 or len({c["id"] for c in flat})!=443 or len({normal(c["prompt"]) for c in flat})!=443:
        raise ValueError("Duplicate prompts or cases")
    return tasks


def identity(tasks,history):
    runtime.verify()
    controls.verify()
    paths = [Path(__file__),Path(confirm27.__file__),runtime.PIN,controls.PINS,old.PINS,
             controls.repeat.PINS,controls.check.PINS,Path(old.history.__file__),
             Path(old.grades.__file__),Path(old.__file__)]
    return dict(tasks=public.digest(tasks),history=public.digest(history),files=prepare.old.files(paths),
                protocol=protocol([c for v in tasks.values() for c in v]))


def screen(tasks):
    pool,_ = prepare.read()
    held = {normal(q) for group in pool.values() for _,q,_ in group}
    held.update(normal(q) for _,q,_ in diagnostics.examples())
    held.update(normal(c["prompt"]) for c in tasks["fresh"])
    blocked = prepare.Filter(held)
    if any(blocked.matches(c["prompt"]) for c in tasks["confirm"]):
        raise ValueError("Confirmation overlaps recent lessons or blind check")
    return dict(earlier=controls.screen(tasks["confirm"]),current=public.digest(sorted(held)))


def retention():
    groups = old.raw_rows()
    planner = Planner("eco")
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = runtime.load(raw=True)
        return {k: sorted(old.old.retention.raw.measure(mx,net,v,planner)) for k,v in groups.items()}


def read(collect=False):
    if collect and PINS.exists():
        raise FileExistsError(PINS)
    tasks = packets()
    all_cases = [c for v in tasks.values() for c in v]
    history = old.history.packet(old.history.inputs())
    stamp = identity(tasks,history)
    pins = dict(identity=stamp,screen=screen(tasks),runs={}) if collect else json.loads(PINS.read_text())
    if pins["identity"]!=stamp:
        raise ValueError("Changed frozen benchmark")

    def once(name,fn):
        path = CACHE / (name+".json")
        if collect:
            if not path.exists():
                print("Collecting",name,flush=True)
                save(path,dict(identity=stamp,run=fn()))
            pins["runs"][name]=digest(path)
        record = json.loads(public_worker.verified(path,pins["runs"][name]))
        if record["identity"]!=stamp:
            raise ValueError("Run identity changed")
        return record["run"]

    candidate = once("candidate",lambda:controls.runner.invoke(worker,all_cases,"candidate"))
    for k in CANDIDATES:
        controls.nano24_controls.validate(all_cases,candidate[k],k)
    extra = tasks["confirm"]
    reference = once("parents",lambda:controls.runner.invoke(worker,extra,"controls"))
    qwen = once("confirm-qwen",lambda:public.infer(QWEN,prompts(extra)))
    controls.runner.validate(QWEN,dict(packet=protocol(extra),run=qwen),extra)
    if qwen["provenance"] != controls.read()[QWEN]["provenance"]:
        raise ValueError("Different Qwen reference")
    reference[QWEN] = qwen
    for k in (worker.BASE,worker.OLD,QWEN):
        controls.nano24_controls.validate(extra,reference[k],k)
    raw = once("retention",retention)
    earlier = once("history",lambda:controls.runner.invoke(worker,[c for _,c in history],"history"))
    if identity(tasks,history)!=stamp:
        raise ValueError("Changed inputs during comparison")
    if collect:
        save(PINS,pins)
    return tasks,candidate,reference,raw,history,earlier


if __name__=="__main__":
    read(collect=True)
    print("First answers sealed",digest(PINS))
