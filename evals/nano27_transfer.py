"""Sealed additional reading sample after the original 2.7 trial."""
import json
from pathlib import Path

from evals import nano27 as trial, nano27_collect as collect, transfer27, public, public_worker
from evals.nano12_controls import protocol, prompts, save
from model.nano11.sources import digest, normal
from model.nano27 import literal, prepare

PINS = Path(__file__).with_name("nano27_transfer_first.json")
FIRST = collect.CACHE / "transfer"
QWEN = collect.QWEN


def cases():
    rows = transfer27.cases()
    for group in (rows[:80],rows[40:]):
        collect.controls.repeat.validate_packet(group)
    if (len(rows)!=120 or len({r["id"] for r in rows})!=120
            or len({normal(r["prompt"]) for r in rows})!=120 or len({r["pair"] for r in rows})!=60
            or any(r["task"]!="language" or r["section"]!="language" for r in rows)
            or sum(r["expected"]=="unknown" for r in rows)!=12):
        raise ValueError("Invalid additional assessment")
    return rows


def identity(rows):
    literal.verify()
    record = json.loads(trial.REPORT.read_text())
    if (record["first"]!=digest(collect.PINS) or any(digest(prepare.old.ROOT/k)!=sha
            for k,sha in record["files"].items())):
        raise ValueError("Primary results changed")
    paths = [Path(__file__),Path(transfer27.__file__),Path(collect.__file__),Path(collect.worker.__file__),
             trial.REPORT,collect.PINS,literal.PIN]
    return dict(tasks=public.digest(rows),protocol=protocol(rows),files=prepare.old.files(paths))


def read(start=False):
    rows = cases()
    stamp = identity(rows)
    if start:
        if PINS.exists():
            raise FileExistsError(PINS)
        all_prior = collect.packets()
        screen = collect.screen(dict(fresh=all_prior["fresh"]+all_prior["confirm"],confirm=rows))
        audit = trial.exposure(dict(fresh=rows,confirm=all_prior["confirm"]))
        pins = dict(identity=stamp,screen=screen,audit=audit,runs={})
        FIRST.mkdir(mode=0o700,exist_ok=True)
    else:
        pins = json.loads(PINS.read_text())
    if pins["identity"]!=stamp:
        raise ValueError("Changed additional evaluation")
    arms = {}
    for name in ("controls","candidate",QWEN):
        path = FIRST/(name+".json")
        if start:
            if not path.exists():
                print("Collecting",name,flush=True)
                run = (public.infer(QWEN,prompts(rows)) if name==QWEN else
                       collect.controls.runner.invoke(collect.worker,rows,name))
                save(path,dict(identity=stamp,run=run))
            pins["runs"][name]=digest(path)
        packet = json.loads(public_worker.verified(path,pins["runs"][name]))
        if packet["identity"]!=stamp:
            raise ValueError("Changed first response inputs")
        run = packet["run"]
        if name==QWEN:
            collect.controls.runner.validate(QWEN,dict(packet=protocol(rows),run=run),rows)
            if run["provenance"]!=collect.controls.read()[QWEN]["provenance"]:
                raise ValueError("Changed raw Qwen reference")
            run = {QWEN:run}
        expected = {QWEN} if name==QWEN else set(collect.CANDIDATES) if name=="candidate" else {
            trial.BASE,trial.OLD}
        if set(run)!=expected:
            raise ValueError("Incorrect comparison arms")
        for k,arm in run.items():
            controls = collect.controls.nano24_controls.validate(rows,arm,k)["cases"]
            if any(type(r["generation_tokens"]) is not int or type(r["prompt_tokens"]) is not int
                   or k in (trial.OLD,trial.RAW) and r["route"]!="language" for r in controls):
                raise ValueError("Invalid budget or raw route")
            arms[k]=controls
    if identity(rows)!=stamp:
        raise ValueError("Changed additional sample")
    if start:
        save(PINS,pins)
    return rows,arms


if __name__=="__main__":
    read(start=True)
    print("Additional controls and candidates sealed",digest(PINS))
