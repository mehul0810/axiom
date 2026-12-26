"""Collect once and freeze all responses before running the graders."""
import json
from pathlib import Path

from evals import nano18_controls as runner, nano21_collect as previous, nano21_worker, public
from evals import nano22_controls as controls, nano22_worker as worker, public_worker
from evals.nano12_controls import protocol, save
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano22 import prepare, train

HERE = Path(__file__).parent
PINS = HERE/"nano22_first.json"
BASE = nano21_worker.BASE
ARMS = (BASE,*prepare.ARMS)
DEV = ("dev-instruction","dev-program")


def packets():
    dev = prepare.read()[0]["dev"]
    for key in DEV:
        records = dev[key[4:]]
        yield key,[dict(id=f"{key}-{i}",suite=key,prompt=r[1],expected=r[2],
                        probes=r[3] if key=="dev-program" else None)
                   for i,r in enumerate(records)]
    yield "blind",controls.packet()
    for key,cases in previous.packets():
        if key!="retention":
            yield key,cases


def select(groups,arm):
    return [c for k,rows in groups.items() if arm!=BASE or k in DEV for c in rows]


def validate(arm,rows,cases,fit,tok):
    expected = fit["identity"]["parent"] if arm==BASE else fit["arms"][arm]["sha256"]
    if rows["model"]!=arm or rows["weights"]!=expected:
        raise ValueError("Wrong model")
    for item,case in zip(rows["cases"],cases,strict=True):
        count = item["generation_tokens"]
        if (item["id"]!=case["id"] or not isinstance(item["answer"],str)
                or item["prompt_tokens"]!=len(nano.prompt_ids(tok,case["prompt"],384))
                or item["finish_reason"] not in ("stop","length") or not 1<=count<=384
                or item["finish_reason"]=="length" and count!=384):
            raise ValueError("Invalid first response")
    return rows["cases"]


def file(arm):
    return controls.CACHE/(arm+".json")


def identity(groups):
    paths = (Path(__file__),Path(worker.__file__),train.PIN,controls.PINS,HERE/"nano21_results.json",
             HERE/"nano21.py",HERE/"nano21_language.py",HERE/"unseen19.py",HERE/"unseen22.py",
             HERE/"nano22.py",HERE/"public.py",HERE/"nano19.py",HERE/"nano18.py",HERE/"nano11_gate.py",
             HERE/"unseen20.py",HERE/"unseen21.py",HERE/"holdout18.py",HERE/"holdout18_code.py",
             HERE/"public_code.py",HERE/"public_tasks.py",HERE/"public_repoqa.py",
             HERE/"nano22_retention.py",HERE/"nano22_retention.json",HERE.parent/"src/axiom/tools/checks.py")
    return dict(source={p.name:digest(p) for p in paths},packets={k:protocol(v) for k,v in groups.items()},
                tests={k:public.digest(v) for k,v in groups.items()})


def read(groups,fit):
    pins = json.loads(PINS.read_text())
    if pins["identity"]!=identity(groups):
        raise ValueError("Worker, controls, questions or scoring inputs changed")
    tok = nano.Tokenizer()
    result = {k:[] for k in groups}
    for arm in ARMS:
        data = json.loads(public_worker.verified(file(arm),pins[arm]))
        if data["identity"]!=pins["identity"]:
            raise ValueError("Stale pilot answers")
        rows = validate(arm,data["run"],select(groups,arm),fit,tok)
        start = 0
        for k,cases in groups.items():
            if k not in DEV and arm==BASE:
                continue
            result[k].append(dict(model=arm,cases=rows[start:start+len(cases)]))
            start += len(cases)
        if start!=len(rows):
            raise ValueError("Unused responses")
    return result


def main():
    fit = train.audit()
    groups = dict(packets())
    pins = dict(identity=identity(groups))
    tok = nano.Tokenizer()
    for arm in ARMS:
        cases = select(groups,arm)
        path = file(arm)
        if not path.exists():
            if PINS.exists():
                raise FileNotFoundError("Missing previously frozen answer file")
            print("Collecting",arm,len(cases),flush=True)
            record = runner.invoke(worker,cases,arm)
            save(path,dict(identity=pins["identity"],run=record))
        data = json.loads(path.read_text())
        if data["identity"]!=pins["identity"]:
            raise ValueError("Mismatched first responses")
        validate(arm,data["run"],cases,fit,tok)
        pins[arm] = digest(path)
    if pins["identity"]!=identity(dict(packets())) or train.audit()!=fit:
        raise ValueError("Changed packet or checkpoint")
    if not PINS.exists():
        save(PINS,pins)
    read(groups,fit)


if __name__=="__main__":
    main()
