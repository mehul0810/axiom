"""Collect write-once paired responses before any new model is graded."""
import json
from pathlib import Path

from evals import nano18_collect as old,nano18_controls as controls,nano18_guard_collect as previous
from evals import nano19_controls as baselines,nano19_worker as worker,public_worker,unseen19
from evals.nano12_controls import protocol,save
from model.nano11.sources import digest

PINS = Path(__file__).with_name("nano19_first.json")


def packets():
    yield "unseen",unseen19.cases()
    for name,source in old.PUBLIC.items():
        yield name,source()
    prompts = previous.prompts()
    yield "retention",prompts["fresh"]+prompts["retention"]


def path(name):
    return baselines.FOLDER/(name+".raw.json")


def validate(name,cases,data,pin):
    history = name=="retention"
    if (data["packet"]!=protocol(cases) or data["pin"]!=pin
            or data["mode"]!=("retention" if history else "both")):
        raise ValueError("Wrong prompts, model or mode")
    for row,case in zip(data["rows"],cases,strict=True):
        if row["id"]!=case["id"] or not 0<row["prompt_tokens"]<=1664:
            raise ValueError("Invalid input")
        keys = {"id","prompt_tokens"}
        if history and set(row)==keys:
            continue
        expected = (worker.KEY,"previous" if history else worker.BASE)
        if set(row)!=keys.union(expected):
            raise ValueError("Missing or extra result")
        for key in expected:
            result = row[key]
            if (set(result)!={"answer","finish_reason","generation_tokens","route"}
                    or not isinstance(result["answer"],str) or result["finish_reason"] not in ("stop","length")
                    or not 1<=result["generation_tokens"]<=384
                    or result["finish_reason"]=="length" and result["generation_tokens"]!=384):
                raise ValueError("Invalid first response")
        route = row[worker.KEY]["route"]
        if route not in worker.runtime.ROUTES or history and route=="fallback":
            raise ValueError("Unexpected decision")
        if not history and (row[worker.BASE]["route"]!="language" or
                            route=="language" and row[worker.KEY]!=row[worker.BASE]):
            raise ValueError("Inconsistent generator output")
    return data["rows"]


def read(name,cases,pin):
    expected = json.loads(PINS.read_text())[name]
    return validate(name,cases,json.loads(public_worker.verified(path(name),expected)),pin)


def main():
    pin = worker.checked()
    hashes = {}
    for name,cases in packets():
        file = path(name)
        if not file.exists():
            print("Collecting",name,len(cases),flush=True)
            run = controls.invoke(worker,cases,"retention" if name=="retention" else "both")
            save(file,dict(packet=protocol(cases),**run))
        validate(name,cases,json.loads(file.read_text()),pin)
        hashes[name] = digest(file)
    if not PINS.exists():
        save(PINS,hashes)
    if hashes!=json.loads(PINS.read_text()) or worker.checked()!=pin:
        raise ValueError("First responses or model changed")


if __name__=="__main__":
    main()
