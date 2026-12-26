"""Freeze all integrated decisions and new unassisted replies before grading."""
import json
from pathlib import Path

from evals import nano18_controls as runner, nano23_collect as prior, nano23_grades
from evals import nano24_controls as controls, nano24_worker as worker, public, public_worker
from evals.nano12_controls import save, protocol
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano24 import runtime

KEY, RAW = worker.KEY,worker.RAW
HERE = Path(__file__).parent
PINS = HERE/"nano24_first.json"
FILES = {k:controls.CACHE/(k+".json") for k in (KEY,RAW)}


def packets():
    return dict(prior.packets(),**controls.packets())


def identity(groups):
    runtime.verify()
    controls.controls()
    paths = [Path(__file__),Path(worker.__file__),HERE/"nano24_grades.py",runtime.PIN,
             controls.PINS,prior.PINS,nano23_grades.REPORT,nano23_grades.GRADES]
    return dict(files={str(p.relative_to(public_worker.ROOT)):digest(p) for p in paths},
                groups={k:dict(tasks=public.digest(cases),protocol=protocol(cases)) for k,cases in groups.items()})


def validate(groups,run,key):
    if run["model"]!=key or len(run["cases"])!=sum(map(len,groups.values())):
        raise ValueError("Incomplete comparison or wrong arm")
    if len(run["proposals"])!=(0 if key==RAW else len(run["cases"])):
        raise ValueError("Incomplete coverage diagnostic")
    proposals = iter(run["proposals"])
    tok = nano.Tokenizer()
    result = {}
    cursor = iter(run["cases"])
    for name,items in groups.items():
        result[name] = []
        for c in items:
            row = next(cursor)
            if key==KEY:
                proposal = next(proposals)
                if (proposal is not None and (not proposal or proposal not in c["prompt"])
                        or row["route"]=="span" and row["answer"]!=proposal):
                    raise ValueError("Invalid reader proposal")
            fields = {"id","route","prompt_tokens"}
            if (row["id"]!=c["id"] or row["prompt_tokens"]!=len(nano.prompt_ids(tok,c["prompt"],384))
                    or row["route"] not in (("language",) if key==RAW else ("inherit","span"))):
                raise ValueError("Mismatched request or route")
            if row["route"]!="inherit":
                fields.update(("answer","generation_tokens","finish_reason"))
                controls.validate([c],dict(model=key,cases=[row]),key)
                if row["route"]=="span" and (not row["answer"].strip() or row["answer"] not in c["prompt"]
                         or row["finish_reason"]!="stop" or row["generation_tokens"]!=1+len(tok.encode(row["answer"]))):
                    raise ValueError("Invalid grounded copy")
            if set(row)!=fields:
                raise ValueError("Unrecognized response fields")
            result[name].append(row)
    return result


def read(collect=False):
    groups = packets()
    original = identity(groups)
    pins = dict(identity=original,arms={})
    actions = []
    for key,path in FILES.items():
        subset = groups if key==KEY else controls.packets()
        if collect and not path.exists():
            print("Collecting",key,flush=True)
            rows = [r for group in subset.values() for r in group]
            run = runner.invoke(worker,rows,"raw" if key==RAW else "integrated")
            save(path,dict(identity=original,run=run))
        pins["arms"][key] = digest(path)
        record = json.loads(public_worker.verified(path,pins["arms"][key]))
        if record["identity"]!=original:
            raise ValueError("Changed sources or first answers")
        actions.append(validate(subset,record["run"],key))
    if original!=identity(packets()):
        raise ValueError("Changed evaluation inputs")
    if collect:
        save(PINS,pins)
    if pins!=json.loads(PINS.read_text()):
        raise ValueError("Mismatched first answers")
    return groups,*actions


if __name__=="__main__":
    read(collect=not PINS.exists())
