"""Reserve paired tests and verify the two 2.7 controls and raw Qwen reference."""
import argparse
import json
from pathlib import Path

from evals import nano27_collect as previous, nano27_transfer as transfer, nano27_literal as check
from evals import nano28_worker as worker, public, public_worker
from evals.nano12_controls import save, prompts, protocol
from model.nano11.sources import digest, normal
from model.nano21.prepare import Filter
from model.nano27 import prepare as prior, diagnostics, reading

CACHE = public.CACHE/"nano28"
HERE = Path(__file__).parent
PLAN = prior.HERE.parent/"nano28"/"PLAN.md"
QWEN = previous.QWEN
SAMPLES = ("fresh","confirm")
BASES = (worker.BASE, worker.OLD, QWEN)
runner = previous.controls.runner
validate = previous.controls.nano24_controls.validate


def pin(name):
    if name not in SAMPLES:
        raise ValueError("Unknown assessment")
    return HERE/("nano28_"+name+".json")


def cases(name):
    if name=="fresh":
        from evals import unseen28 as source
    elif name=="confirm":
        from evals import confirm28 as source
    else:
        raise ValueError("Unknown assessment")
    rows = source.cases()
    n,language = (120,40) if name=="fresh" else (80,0)
    if (len(rows)!=n+language or len({r["id"] for r in rows})!=len(rows)
            or len({normal(r["prompt"]) for r in rows})!=len(rows)
            or len({r["pair"] for r in rows})*2!=len(rows)
            or [r["section"] for r in rows]!=["mixed"]*n+["language"]*language
            or [r["task"] for r in rows]!=["extraction","calculation"]*(n//2)+["language"]*language
            or any(a["pair"]!=b["pair"] or a["expected"]==b["expected"]
                   for a,b in zip(rows[::2],rows[1::2],strict=True))
            or any(r["suite"]!="instruction" or r["form"]!="literal" or
                   not isinstance(r["expected"],str) or not r["expected"].strip() for r in rows)
            or any(not r["expected"].isascii() or not r["expected"].isdigit() for r in rows[:n])
            or sum(r["expected"]=="unknown" for r in rows[n:])!=language//10):
        raise ValueError("Incomplete or misaligned independent cases")
    return rows


def past():
    return previous.controls.cases()+previous.confirm27.cases()+transfer.cases()


def screen(name,rows):
    earlier = previous.controls.screen(rows)
    pool,selected = prior.read()
    protected = {normal(s) for group in pool.values() for _,q,a in group for s in (q,a)}
    protected.update(normal(e["passage"]) for data in selected.values() for e in data)
    protected.update(normal(q) for _,q,_ in diagnostics.examples())
    protected.update(normal(r["prompt"]) for r in past())
    if name=="confirm":
        protected.update(normal(r["prompt"]) for r in cases("fresh"))
    blocked = Filter(protected)
    if any(blocked.matches(r["prompt"]) for r in rows):
        raise ValueError("Overlap in recent data or controls")
    return dict(earlier=earlier,count=len(protected),sha256=public.digest(sorted(protected)))


def identity(name,rows):
    reading.verify()
    src = "unseen28" if name=="fresh" else "confirm28"
    files = [HERE/(src+".py"), HERE.parent/("test_"+src+".py"), Path(__file__), PLAN,
             Path(worker.__file__), Path(runner.__file__),Path(previous.__file__),previous.PINS,
             transfer.PINS,check.REPORT,reading.PIN,prior.PIN,Path(previous.controls.__file__)]
    if name=="confirm":
        files.append(pin("fresh"))
    return dict(tasks=public.digest(rows),protocol=protocol(rows),files=prior.old.files(files))


def verify(name):
    path = pin(name)
    record = json.loads(path.read_text())
    if (identity(name,cases(name))!=record["identity"] or set(record["runs"])!={"parents",QWEN}
            or any(digest(CACHE/name/(k+".json"))!=sha for k,sha in record["runs"].items())):
        raise ValueError("Changed comparison controls")
    return record


def read(name,collect=False):
    rows = cases(name)
    stamp = identity(name,rows)
    folder = CACHE/name
    if collect:
        if pin(name).exists():
            raise FileExistsError(pin(name))
        folder.mkdir(parents=True,mode=0o700,exist_ok=True)
        pins = dict(identity=stamp,screen=screen(name,rows),runs={})
    else:
        pins = verify(name)
    arms = {}
    for k in ("parents",QWEN):
        path = folder/(k+".json")
        if collect:
            if not path.exists():
                print("Collecting",name,k,flush=True)
                run = (public.infer(k,prompts(rows)) if k==QWEN else runner.invoke(worker,rows,"controls"))
                save(path,dict(identity=stamp,packet=protocol(rows),run=run))
            pins["runs"][k] = digest(path)
        data = json.loads(public_worker.verified(path,pins["runs"][k]))
        if data["identity"]!=stamp or data["packet"]!=protocol(rows):
            raise ValueError("Changed prompt-only packet")
        if k==QWEN:
            arm = runner.validate(k,data,rows)
            if arm["provenance"]!=previous.controls.read()[k]["provenance"]:
                raise ValueError("Different raw Qwen reference")
            arms[k]=validate(rows,arm,k)
        else:
            if set(data["run"])!=set(BASES[:2]):
                raise ValueError("Missing control")
            for model,arm in data["run"].items():
                arms[model]=validate(rows,arm,model)
    if identity(name,rows)!=stamp:
        raise ValueError("Changed assessment")
    if collect:
        save(pin(name),pins)
    return arms


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample",choices=SAMPLES)
    name = parser.parse_args().sample
    read(name,not pin(name).exists())
    print("Verified",name,digest(pin(name)))
