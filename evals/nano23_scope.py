"""Post-fit scope diagnostic. Keep known failures and targeted tests apart from the first test."""
from collections import Counter
import json
from pathlib import Path
from secrets import SystemRandom
import sys

from evals import nano23_supplement as review, nano23_transfer, public, public_worker
from evals.nano12_controls import prompts, protocol, save
from model.nano11.sources import digest, normal
from model.nano23 import runtime, prepare

CACHE = review.CACHE/"scope"
PINS = Path(__file__).with_name("nano23_scope_first.json")
REPORT = Path(__file__).with_suffix(".json")
RATINGS = CACHE/"ratings.json"
BLIND = CACHE/"anonymous.json"
FIRST = CACHE/"first.json"


def tasks():
    rows = nano23_transfer.cases()
    if (Counter(c["suite"] for c in rows)!=dict.fromkeys(("writing","program","transform","reading"),6)
            or any(a["suite"]!=b["suite"] or a["expected"]==b["expected"]
                   for a,b in zip(rows[::2],rows[1::2],strict=True))):
        raise ValueError("Incomplete diagnostic")
    prompts_seen = {normal(c["prompt"]) for c in rows}
    if len(prompts_seen)!=24 or len({c["id"] for c in rows})!=24:
        raise ValueError("Repeated diagnostic")
    data,meta = prepare.read()
    if meta!=runtime.verify()["data"]:
        raise ValueError("Changed training provenance")
    protected = prepare.exclude()
    for group in data.values():
        for name,entries in group.items():
            for r in entries:
                if normal(r if name=="inherit" else r[1]) in prompts_seen:
                    raise ValueError("Duplicate training or development prompt")
    if any(normal(c["prompt"]) in protected.exact for c in rows):
        raise ValueError("Duplicate assessment prompt")
    # These four are not new, and do not contribute to any transfer score.
    checks = [
        "One friendly reminder sentence preserving the event, exact time, date and location. No extra facts.",
        "A Python function label with the requested signature returning name.strip().upper() or equivalent.",
        "A Python function net returning (total - fee) ** 2 or equivalent.",
        "A Python function adjusted with the requested signature returning 2 * (points + bonus) or equivalent.",
    ]
    return rows+[dict(id=f"review-{i}",suite="previously-reviewed",prompt=q,expected=check)
                 for i,(q,check) in enumerate(zip(prepare.REVIEW,checks,strict=True))]


def identity(rows):
    paths = [Path(__file__), Path(nano23_transfer.__file__), Path(review.__file__),
             runtime.PIN, review.PINS, review.REPORT, review.candidate.PINS]
    return dict(packet=protocol(rows),cases=public.digest(rows),files={p.name:digest(p) for p in paths})


def recover(cases,record):
    if record["identity"]!=identity(cases):
        raise ValueError("Changed diagnostic inputs")
    runs = record["runs"]
    review.runner.validate(review.QWEN,dict(packet=protocol(cases),run=runs[review.QWEN]),cases)
    return review.anonymous(cases,runs,record["order"])


def collect():
    cases = tasks()
    original = identity(cases)
    CACHE.mkdir(mode=0o700,exist_ok=True)
    if not FIRST.exists():
        runs = {review.BASE:review.runner.invoke(review.controls.worker,cases),
                review.KEY:review.runner.invoke(review.candidate.worker,cases),
                review.QWEN:public.infer(review.QWEN,prompts(cases))}
        order = [SystemRandom().sample(review.MODELS,3) for _ in cases]
        save(FIRST,dict(identity=original,runs=runs,order=order))
    rows = recover(cases,json.loads(FIRST.read_text()))
    if not BLIND.exists():
        save(BLIND,rows)
    if rows!=json.loads(BLIND.read_text()) or original!=identity(tasks()):
        raise ValueError("Changed diagnostic")
    save(PINS,dict(identity=original,first=digest(FIRST),anonymous=digest(BLIND)))


def read(grade=False):
    cases = tasks()
    pins = json.loads(PINS.read_text())
    record = json.loads(public_worker.verified(FIRST,pins["first"]))
    rows = recover(cases,record)
    if pins["identity"]!=identity(cases) or rows!=json.loads(public_worker.verified(BLIND,pins["anonymous"])):
        raise ValueError("Changed blind questions")
    sha = digest(RATINGS)
    ratings = json.loads(public_worker.verified(RATINGS,sha))
    review.score(cases,rows,record["order"],ratings)
    result = dict(first=digest(PINS),ratings=sha)
    for name,part in (("targeted",slice(24)),("previously_reviewed",slice(24,28))):
        order = record["order"][part]
        result[name] = review.score(cases[part],rows[part],order,ratings[part])
        result[name]["routes"] = dict(Counter(r["route"] for r in record["runs"][review.KEY]["cases"][part]))
        if name=="targeted":
            judged = [{model:r[k] for k,model in zip("ABC",keys,strict=True)}
                      for r,keys in zip(ratings[part],order,strict=True)]
            result[name]["complete"] = {m:sum(a[m] and b[m] for a,b in zip(judged[::2],judged[1::2],strict=True))
                                         for m in review.MODELS}
            result[name]["losses"] = sum(r[review.BASE] and not r[review.KEY] for r in judged)
    if grade:
        save(REPORT,result)
    if result!=json.loads(REPORT.read_text()):
        raise ValueError("Changed scope assessment")
    return result


if __name__=="__main__":
    if sys.argv[1:]==["collect"]:
        collect()
    elif sys.argv[1:] in ([],["grade"]):
        print(json.dumps(read(bool(sys.argv[1:])),indent=2))
    else:
        raise SystemExit("Expected collect, grade or no arguments")
