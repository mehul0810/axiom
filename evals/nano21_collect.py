"""Collect write-once paired responses before any new model is graded."""
import json
from evals import public
from pathlib import Path

from evals import nano18_controls as controls,nano20_collect as previous
from evals import nano21_controls as baselines,nano21_worker as worker,public_worker,unseen21
from evals.nano12_controls import protocol,save
from model.nano11.sources import digest

PINS = Path(__file__).with_name("nano21_first.json")


def packets():
    yield "new",unseen21.cases()
    yield from previous.packets()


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
        if route not in worker.runtime.ROUTES or history and (route=="fallback" or
                row["previous"]["route"] not in worker.previous.ROUTES):
            raise ValueError("Unexpected decision")
        if not history and row[worker.BASE]["route"]!="language":
            raise ValueError("Inconsistent generator output")
    return data["rows"]


ROUTES = Path(__file__).with_name("nano21_routes.json")


def route_record(rows, name):
    result = []
    for row in rows:
        entry = row.get(worker.KEY)
        if not entry and name!="retention":
            raise ValueError("Missing assessed response")
        decision = dict(id=row["id"],prompt_tokens=row["prompt_tokens"],
                        route=entry["route"] if entry else "fallback")
        if decision["route"] in ("instruction","program"):
            decision["answer"] = entry["answer"]
        result.append(decision)
    return result


def read(name,cases,pin):
    expected = json.loads(PINS.read_text())[name]
    rows = validate(name,cases,json.loads(public_worker.verified(path(name),expected)),pin)
    routes = json.loads(ROUTES.read_text())
    if (routes["model"]!=public.digest(pin) or routes["first"]!=digest(PINS)
            or routes[name]!=public.digest(route_record(rows,name))):
        raise ValueError("Route replay does not support the saved answers")
    return rows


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
    # Independently repeat just the decisions, on a fresh load without the records.
    groups = list(packets())
    prompts = [case for _,cases in groups for case in cases]
    replay = controls.invoke(worker,prompts,"replay")
    if replay["pin"]!=pin or len(replay["rows"])!=len(prompts):
        raise ValueError("Incomplete on-device replay")
    record = dict(first=digest(PINS),model=public.digest(pin))
    start = 0
    for name,cases in groups:
        data = json.loads(public_worker.verified(path(name),hashes[name]))
        rows = validate(name,cases,data,pin)
        actual = replay["rows"][start:start+len(rows)]
        if route_record(rows,name)!=actual:
            raise ValueError(f"Inconsistent earlier paths in {name}")
        record[name] = public.digest(actual)
        start += len(rows)
    if not ROUTES.exists():
        save(ROUTES,record)
    if json.loads(ROUTES.read_text())!=record:
        raise ValueError("Changed routing evidence")
    print("Verified routing on", start, "prompts")


if __name__=="__main__":
    main()
