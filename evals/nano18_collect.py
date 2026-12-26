"""Collect private first responses before opening any candidate grades."""
import json
from pathlib import Path

from evals import fresh17,holdout18,holdout18_code,nano17,public,public_worker
from evals import nano18_controls as controls,nano18_worker as worker
from evals.nano12_controls import protocol,save
from model.nano11.sources import digest

FOLDER = public.CACHE/"nano18"
FIRST = Path(__file__).with_name("nano18_first.json")
PUBLIC = {"holdout":holdout18.cases,"code":holdout18_code.cases,"expanded":nano17.PACKETS["expanded"]}
HISTORY = {k:v for k,v in nano17.PACKETS.items() if k!="expanded"}
HISTORY["fresh17"] = fresh17.cases
ALL = (*PUBLIC,"history")


def packets():
    for name,source in PUBLIC.items():
        yield name,source()
    yield "history",[row for source in HISTORY.values() for row in source()]


def path(name):
    return FOLDER/(name+".raw.json")


def validate(data,name,cases,pin):
    if data["packet"]!=protocol(cases):
        raise ValueError("Different evaluation inputs")
    history = name=="history"
    keys = worker.KEYS[-1:] if history else worker.KEYS
    for key,arm in zip(keys,data["arms"],strict=True):
        raw = key==worker.KEYS[0]
        if (arm["model"]!=key or arm["mode"]!=("language" if raw else "integrated")
                or arm["mlx"]!=pin["mlx"] or arm["provenance"]!=pin):
            raise ValueError("Different model")
        for row,case in zip(arm["cases"],cases,strict=True):
            route = row["route"]
            if (row["id"]!=case["id"] or route not in ("language","parent",*worker.runtime.READERS)
                    or (raw and route!="language")):
                raise ValueError("Wrong route or case")
            fields = {"id","prompt_tokens","route"}
            if not history or route!="parent":
                fields.update(("answer","finish_reason","generation_tokens"))
            if set(row)!=fields:
                raise ValueError("Unexpected fields in first response")
    return data["arms"]


def read(name,cases,pin):
    expected = json.loads(FIRST.read_text())[name]
    data = json.loads(public_worker.verified(path(name),expected))
    return validate(data,name,cases,pin)


def main():
    pin = worker.checked()
    FOLDER.mkdir(mode=0o700,exist_ok=True)
    for name,cases in packets():
        if not path(name).exists():
            print("Collecting",name,len(cases),flush=True)
            options = ["--changes"] if name=="history" else []
            arms = controls.invoke(worker,cases,*options)
            save(path(name),dict(packet=protocol(cases),arms=arms))
        validate(json.loads(path(name).read_text()),name,cases,pin)
    hashes = {k:digest(path(k)) for k in ALL}
    if not FIRST.exists():
        save(FIRST,hashes)
    if hashes!=json.loads(FIRST.read_text()) or worker.checked()!=pin:
        raise ValueError("Changed first responses or model")


if __name__=="__main__":
    main()
