"""Seal and compare a new, independently authored reading packet after the first experiment."""
import json
from pathlib import Path
import sys

from evals import transfer29 as source,nano29_controls as controls,nano29_repeat as repeat
from evals.nano29_collect import BASE,PEERS,QWEN,refs,prior,protocol,public,public_worker,save,digest,prepare
from evals.nano12_controls import prompts
from model.nano11.sources import normal

PIN = refs.HERE/"nano29_transfer_sample.json"
PINS = refs.HERE/"nano29_transfer_first.json"
KEY = repeat.worker.KEY
MODELS = (BASE,KEY,*PEERS,QWEN)


def identity(rows):
    paths = [Path(__file__),Path(source.__file__),prepare.ROOT/"test_transfer29.py",controls.PIN,
             repeat.separate.PIN,Path(repeat.worker.__file__),Path(repeat.original.worker.__file__),
             Path(refs.peers.__file__),refs.peers.PINS,prepare.PIN]
    return dict(tasks=public.digest(rows),packet=protocol(rows),files=prepare.prior.prior.old.files(paths))


def cases(freeze=False):
    rows = source.cases()
    if (len(rows)!=80 or len({r["pair"] for r in rows})!=40 or len({r["id"] for r in rows})!=80
            or any(r["task"]!="language" or r["suite"]!="instruction" or r["form"]!="literal"
                   or not r["expected"].strip() or r["expected"] not in r["prompt"] for r in rows)
            or any(a["pair"]!=b["pair"] or a["expected"]==b["expected"]
                   for a,b in zip(rows[::2],rows[1::2],strict=True))):
        raise ValueError("Invalid comprehension packet")
    start = identity(rows)
    if freeze:
        if PIN.exists():
            raise FileExistsError(PIN)
        data = prepare.read()
        held = {normal(c["prompt"]) for c in repeat.original.packets()[1]}
        for k in ("prose","text_dev","text_test"):
            held.update(map(normal,data[k]))
        for k in ("guard","dev","code_dev","train_language","arithmetic","drills","train_code","replay"):
            held.update(normal(t) for _,q,a in data[k] for t in (q,a))
        blocked = prepare.Filter(held)
        if any(blocked.matches(r["prompt"]) for r in rows):
            raise ValueError("Follow-up overlaps earlier material")
        screened = controls.extra.screen(rows,prepare.prior.read())
        if start!=identity(source.cases()):
            raise ValueError("Changed follow-up")
        save(PIN,dict(identity=start,prior=screened,held=public.digest(sorted(held))))
    if json.loads(PIN.read_text())["identity"]!=start:
        raise ValueError("Changed sample")
    return rows


def infer(key,rows):
    if key==QWEN:
        return public.infer(key,prompts(rows))
    module = repeat.worker if key==KEY else repeat.original.worker if key==BASE else refs.peers
    return refs.previous.runner.invoke(module,rows,key)


def read(collect=False):
    rows = cases()
    repeat.separate.verify()
    stamp = digest(PIN)
    if collect and PINS.exists():
        raise FileExistsError(PINS)
    pin = dict(sample=stamp,files={}) if collect else json.loads(PINS.read_text())
    if pin["sample"]!=stamp:
        raise ValueError("Changed sample identity")
    arms = {}
    for key in MODELS:
        path = refs.CACHE/("transfer-"+key+".json")
        if collect:
            if not path.exists():
                print("Collect",key,flush=True)
                save(path,dict(sample=stamp,packet=protocol(rows),run=infer(key,rows)))
            pin["files"][key]=digest(path)
        record = json.loads(public_worker.verified(path,pin["files"][key]))
        if record["sample"]!=stamp or record["packet"]!=protocol(rows):
            raise ValueError("Wrong packet")
        arm = refs.previous.validate(rows,record["run"],key)
        if key in PEERS and arm["provenance"]!=refs.peers.verify(key):
            raise ValueError("Different peer")
        if key==QWEN:
            refs.previous.runner.validate(key,record,rows)
            if arm["provenance"]!=refs.previous.read("fresh")[key]["provenance"]:
                raise ValueError("Different Qwen snapshot")
        arms[key] = arm["cases"]
    if cases()!=rows or digest(PIN)!=stamp or set(pin["files"])!=set(MODELS):
        raise ValueError("Changed inputs")
    if collect:
        save(PINS,pin)
    return rows,arms


if __name__=="__main__":
    if sys.argv[1:]==["--freeze"]:
        cases(True)
    elif sys.argv[1:]==["--collect"]:
        read(True)
    else:
        read()
    print("Verified comprehension packet")
