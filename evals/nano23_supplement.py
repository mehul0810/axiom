"""A separate, anonymous one-rater review. Never part of the promotion gate."""
import argparse
from collections import Counter
import json
from pathlib import Path
from secrets import SystemRandom

from evals import nano12_controls as io, nano18_controls as runner, nano23_collect as candidate
from evals import nano23_controls as controls, nano23_everyday as everyday, public, public_worker
from model.nano import __main__ as nano
from model.nano11.sources import digest

BASE, KEY, QWEN = controls.BASE, candidate.KEY, controls.QWEN
MODELS = (BASE, KEY, QWEN)
CACHE = controls.CACHE
FILES = {m:CACHE/("everyday-"+m+".json") for m in MODELS}
ORDER, BLIND, RATINGS = (CACHE/name for name in ("order.json", "anonymous.json", "ratings.json"))
REPORT = Path(__file__).with_suffix(".json")
PINS = REPORT.with_name("nano23_supplement_first.json")


def identity(cases):
    from model.nano23 import runtime
    runtime.verify()
    if (len(cases)!=12 or len({c["id"] for c in cases})!=12
            or len({c["prompt"] for c in cases})!=12 or any(not c["expected"] for c in cases)):
        raise ValueError("Incomplete qualitative review")
    files = [Path(m.__file__) for m in (io, runner, candidate, candidate.worker, controls, controls.worker,
                                        everyday, public, runtime)]
    files += [Path(__file__), runtime.PIN, controls.preserved.trial.PIN, controls.preserved.trial.runtime.PIN]
    return dict(packet=io.protocol(cases), tests=public.digest(cases),
                sources={str(f.relative_to(public_worker.ROOT)):digest(f) for f in files})


def anonymous(cases, runs, order):
    """Only a verified inheritance decision may copy the earlier first answer."""
    actions = candidate.validate({"daily":cases}, runs[KEY])["daily"]
    if runs[BASE]["model"]!=BASE or runs[QWEN]["model"]!=QWEN:
        raise ValueError("Unexpected control")
    tok = nano.Tokenizer()
    rows = []
    cap = public_worker.CAP
    for i,(c,b,d,q,keys) in enumerate(zip(cases,runs[BASE]["cases"],actions,runs[QWEN]["cases"],
                                           order,strict=True),1):
        if (sorted(keys)!=sorted(MODELS) or b["prompt_tokens"]!=len(nano.prompt_ids(tok,c["prompt"],cap))
                or b["route"] not in ("fallback","header","instruction","program")
                or d["route"]!="inherit" and b["route"] not in ("fallback","header")):
            raise ValueError("Invalid permutation, token count or changed direct answer")
        for r in (b,q):
            if (r["id"]!=c["id"] or not isinstance(r["answer"],str)
                    or not 0 < r["prompt_tokens"] <= public_worker.CONTEXT-cap
                    or not 0 < r["generation_tokens"] <= cap or r["finish_reason"] not in ("stop","length")
                    or r["finish_reason"]=="length" and r["generation_tokens"]!=cap):
                raise ValueError("Invalid response")
        answers = {BASE:b["answer"], KEY:b["answer"] if d["route"]=="inherit" else d["answer"], QWEN:q["answer"]}
        rows.append(dict(id=i,prompt=c["prompt"],criteria=c["expected"],
                         **{label:answers[k] for label,k in zip("ABC",keys,strict=True)}))
    return rows


def packet(collect=False):
    cases = everyday.cases()
    stamp = identity(cases)
    pins = dict(identity=stamp, responses={})
    expected = None if collect else json.loads(PINS.read_text())
    if not collect and (not isinstance(expected,dict) or expected.get("identity")!=stamp):
        raise ValueError("Changed supplemental inputs")
    runs = {}
    for model,path in FILES.items():
        if collect and not path.exists():
            print("Collecting",model,flush=True)
            if model==QWEN:
                run = public.infer(model,io.prompts(cases))
            else:
                run = runner.invoke(controls.worker if model==BASE else candidate.worker,cases)
            io.save(path,dict(identity=stamp,packet=stamp["packet"],run=run))
        pins["responses"][model] = digest(path) if collect else expected["responses"][model]
        record = json.loads(public_worker.verified(path,pins["responses"][model]))
        if record["identity"]!=stamp:
            raise ValueError("Stale supplemental responses")
        runs[model] = runner.validate(model,record,cases) if model==QWEN else record["run"]
    if collect and not ORDER.exists():
        rng = SystemRandom()
        io.save(ORDER,[rng.sample(MODELS,len(MODELS)) for _ in cases])
    pins["permutations"] = digest(ORDER) if collect else expected["permutations"]
    order = json.loads(public_worker.verified(ORDER,pins["permutations"]))
    rows = anonymous(cases,runs,order)
    if collect and not BLIND.exists():
        io.save(BLIND,rows)
    pins["anonymous"] = digest(BLIND) if collect else expected["anonymous"]
    if json.loads(public_worker.verified(BLIND,pins["anonymous"]))!=rows or stamp!=identity(everyday.cases()):
        raise ValueError("Changed anonymous packet or sources")
    if collect and not PINS.exists():
        io.save(PINS,pins)
    if pins!=json.loads(PINS.read_text()):
        raise ValueError("Changed supplemental inputs")
    return cases,rows,order


def score(cases,rows,order,ratings):
    if not isinstance(ratings,list):
        raise ValueError("Expected an ordered array of ratings")
    totals = Counter(dict.fromkeys(MODELS,0))
    suites = {}
    for case,row,keys,grade in zip(cases,rows,order,ratings,strict=True):
        if (not isinstance(grade,dict) or set(grade)-{"id","A","B","C","note"}
                or type(grade.get("id"))!=int or grade["id"]!=row["id"]
                or any(type(grade.get(k))!=bool for k in "ABC") or not isinstance(grade.get("note",""),str)
                or any(row[x]==row[y] and grade[x]!=grade[y] for x in "ABC" for y in "ABC")):
            raise ValueError("Missing, shuffled or inconsistent anonymous ratings")
        suite = suites.setdefault(case["suite"],Counter(dict.fromkeys(MODELS,0)))
        suite["total"] += 1
        for label,model in zip("ABC",keys,strict=True):
            totals[model] += grade[label]
            suite[model] += grade[label]
    return dict(total=len(cases), passed=totals, suites=suites)


def read(grade=False):
    cases,rows,order = packet()
    sha = digest(RATINGS)
    ratings = json.loads(public_worker.verified(RATINGS,sha))
    result = dict(first=digest(PINS), ratings=sha, **score(cases,rows,order,ratings))
    if grade and not REPORT.exists():
        io.save(REPORT,result)
    if result!=json.loads(REPORT.read_text()):
        raise ValueError("Changed ratings or supplemental scores")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",nargs="?",choices=("collect","grade","recount"),default="recount")
    action = parser.parse_args().action
    if action=="collect":
        packet(collect=not PINS.exists())
        print("Anonymous review ready",BLIND)
    else:
        print(json.dumps(read(grade=action=="grade"),indent=2))
