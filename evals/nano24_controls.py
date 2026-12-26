"""Reserve new paired tests and seal all three control arms before fitting."""
import json
from pathlib import Path

from evals import nano18_controls as runner, nano23_transfer, nano24_parent as worker
from evals import public, public_worker, unseen22, unseen24
from evals.nano12_controls import protocol, prompts, save
from evals.nano23_controls import QWEN
from model.nano11.sources import digest, normal
from model.nano21.prepare import Filter
from model.nano23 import prepare as previous, runtime

BASE, RAW = worker.BASE,worker.RAW
CACHE = public.CACHE/"nano24"
PINS = Path(__file__).with_suffix(".json")
HERE = public_worker.ROOT/"model/nano24"


def packets():
    broad,reading = unseen24.cases(),unseen24.comprehension()
    if ([c["suite"] for c in broad]!=["instruction"]*20+["implementation"]*20
            or [c["suite"] for c in reading]!=["instruction"]*40
            or len({c["id"] for c in broad+reading})!=80
            or len({normal(c["prompt"]) for c in broad+reading})!=80
            or any(a["pair"]!=b["pair"] for group in (broad,reading)
                   for a,b in zip(group[::2],group[1::2],strict=True))):
        raise ValueError("Missing, duplicate or unmatched task")
    return dict(broad=broad,reading=reading)


def cases():
    return [c for rows in packets().values() for c in rows]


def reserve():
    old = previous.exclude().exact
    old.update(normal(r["prompt"]) for r in nano23_transfer.cases())
    dev = previous.read()[0]["dev"]
    old.update(normal(r if k=="inherit" else r[1]) for k,group in dev.items() for r in group)
    prior = Filter(old)
    fresh = {normal(c["prompt"]) for c in cases()}
    if any(prior.matches(p) for p in fresh):
        raise ValueError("New test intersects an earlier protected prompt")
    return Filter(old|fresh)


def identity():
    runtime.verify()
    paths = [Path(m.__file__) for m in (worker,runner,unseen22,unseen24,unseen22.unseen19)]
    paths += [Path(__file__),runtime.PIN,HERE/"PLAN.md"]
    return dict(procedure=protocol(cases()),tasks=public.digest(cases()),
                files={p.name:digest(p) for p in paths})


def validate(rows,arm,key):
    if arm["model"]!=key:
        raise ValueError("Wrong model")
    for c,r in zip(rows,arm["cases"],strict=True):
        if (r["id"]!=c["id"] or not isinstance(r["answer"],str)
                or not 0<r["prompt_tokens"]<=1664 or not 0<r["generation_tokens"]<=384
                or r["finish_reason"] not in ("stop","length")
                or r["finish_reason"]=="length" and r["generation_tokens"]!=384):
            raise ValueError("Unmatched first answer")
    return arm


def controls(collect=False):
    rows = cases()
    start = identity()
    if collect:
        CACHE.mkdir(mode=0o700,parents=True,exist_ok=True)
        print("Protected strings",len(reserve().exact),flush=True)
    results = {}
    pins = dict(identity=start,runs={})
    for name in ("parents",QWEN):
        path = CACHE/(name+".json")
        if collect and not path.exists():
            print("Collecting",name,flush=True)
            run = runner.invoke(worker,rows) if name=="parents" else public.infer(QWEN,prompts(rows))
            save(path,dict(identity=start,packet=start["procedure"],run=run))
        pins["runs"][name] = digest(path)
        record = json.loads(public_worker.verified(path,pins["runs"][name]))
        if record["identity"]!=start:
            raise ValueError("Different control inputs")
        if name=="parents":
            for k in (BASE,RAW):
                results[k] = validate(rows,record["run"][k],k)
        else:
            results[QWEN] = validate(rows,runner.validate(QWEN,record,rows),QWEN)
    if identity()!=start:
        raise ValueError("Changed protocol")
    if collect:
        save(PINS,pins)
    if pins!=json.loads(PINS.read_text()):
        raise ValueError("Changed baselines")
    return results


if __name__=="__main__":
    controls(collect=not PINS.exists())
