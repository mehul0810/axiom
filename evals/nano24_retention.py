"""Replay integrated Nano 2.3 routes separately from teacher-forced raw retention."""
from collections import Counter
import json
from pathlib import Path
from secrets import SystemRandom
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root),str(root/"src")]

from axiom_resources import Planner, model_session
from evals.nano21_worker import completion
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano23 import runtime as parent

WORKER = __name__=="__main__" and sys.argv[1:]==["worker"]
if not WORKER:
    from evals import nano18_controls as runner, nano20_language, nano22_retention as raw
    from evals import nano23_retention as prior, nano23_scope as scope, nano23_supplement as daily
    from evals import nano24_controls as controls, public, public_worker
    from evals.nano12_controls import save
    from model.nano15 import protection
    from model.nano16.language import delta

    SIZES = dict(prior.SIZES, daily=12, scope=28)
    REPORT = Path(__file__).with_suffix(".json")
    PINS = REPORT.with_name("nano24_retention_first.json")
    FIRST = controls.CACHE/"retention-first.json"
    VERDICTS = controls.CACHE/"retention-grades.json"
    BLIND = controls.CACHE/"retention-anonymous.json"
    RATINGS = controls.CACHE/"retention-ratings.json"


def decide(mx, net, tok, item, planner):
    if set(item)!={"prompt","id"}:
        raise ValueError("Only IDs and prompts may enter inference")
    limit = 160 if item["id"].startswith("rephrased-") else 384
    ids = nano.prompt_ids(tok,item["prompt"],limit)
    route, answer = net.propose(tok.decode(ids[2:-1]))
    row = dict(id=item["id"],route=route,prompt_tokens=len(ids))
    if (route,answer)==parent.INHERIT:
        return row
    if (route!="span" or not isinstance(answer,str) or not answer.strip()
            or answer not in item["prompt"] or planner(limit).check().max_tokens<limit):
        raise ValueError("Invalid span or incomplete budget")
    row["before"] = completion(*parent.generate_counted(mx,net.parent,tok,ids,limit))
    row["after"] = completion(*parent.completion(tok,answer,route,limit))
    return row


def worker(requests):
    from model.nano24 import runtime
    planner,tok = Planner("eco"),nano.Tokenizer()
    rows = []
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = runtime.load()
        for i,item in enumerate(requests):
            if i%64==0:
                planner.before_load()
            rows.append(decide(mx,net,tok,item,planner))
    return rows


def measure_raw(groups):
    """Gold prefixes go to this separate likelihood check only, never to generation."""
    from model.nano24 import runtime
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = runtime.load()
        return {name:{k:sorted(raw.measure(mx,language,rows,planner)) for k,rows in groups.items()}
                for name,language in (("before",net.parent.parent.language),("after",net.language))}


def raw_results(successes):
    if set(successes)!={"before","after"} or any(set(v)!=set(raw.TOTALS) for v in successes.values()):
        raise ValueError("Incomplete raw retention")
    results = {}
    for k,n in raw.TOTALS.items():
        before,after = successes["before"][k],successes["after"][k]
        for ids in (before,after):
            if ids!=sorted(set(ids)) or any(type(i) is not int or not 0<=i<n for i in ids):
                raise ValueError("Invalid raw case IDs")
        if len(before)!=raw.BASELINE[k]:
            raise ValueError("Earlier raw baseline did not reproduce")
        results[k] = dict(total=n,**delta(set(before),set(after)))
    return results


def qualitative():
    """Restore verified 2.3 texts and blind verdicts for checking changed replies."""
    cases,rows,order = daily.packet()
    scope_pins = json.loads(scope.PINS.read_text())
    record = json.loads(public_worker.verified(scope.FIRST,scope_pins["first"]))
    tasks = scope.tasks()
    other = scope.recover(tasks,record)
    if (scope_pins["identity"]!=record["identity"]
            or other!=json.loads(public_worker.verified(scope.BLIND,scope_pins["anonymous"]))):
        raise ValueError("Changed scope evidence")
    for name,source,packet,answers,orders in (
            ("daily",daily,cases,rows,order),("scope",scope,tasks,other,record["order"])):
        report = json.loads(source.REPORT.read_text())
        ratings = json.loads(public_worker.verified(source.RATINGS,report["ratings"]))
        if report["first"]!=digest(source.PINS):
            raise ValueError("Changed review packet")
        daily.score(packet,answers,orders,ratings)
        for i,(c,r,keys,ratings_row) in enumerate(zip(packet,answers,orders,ratings,strict=True)):
            label = "ABC"[keys.index(daily.KEY)]
            yield dict(group=name,id=f"{name}-{i}",prompt=c["prompt"],criteria=c["expected"],
                       previous=r[label],passed=ratings_row[label])


def inputs():
    packet,_ = prior.frozen()
    packet.extend(qualitative())
    if Counter(c["group"] for c in packet)!=SIZES or len({c["id"] for c in packet})!=len(packet):
        raise ValueError("Incomplete integrated retention")
    return packet,raw.retention_rows(nano.Tokenizer())


def identity(packet,groups):
    from model.nano24 import runtime
    runtime.verify()
    paths = [Path(m.__file__) for m in (runtime,parent,prior,raw,runner,nano20_language,protection,
                                        prior.nano21_language,prior.nano22,prior.public_transfer,daily,scope)]
    paths.extend([Path(__file__),runtime.PIN,parent.PIN,prior.PINS,daily.PINS,daily.REPORT,scope.PINS,scope.REPORT])
    return dict(packet=public.digest(packet),raw=public.digest(groups),
                files={str(p.relative_to(public_worker.ROOT)):digest(p) for p in paths})


def validate(packet,rows):
    tok = nano.Tokenizer()
    for c,r in zip(packet,rows,strict=True):
        limit = prior.cap(c)
        fields = {"id","route","prompt_tokens"}
        if r["id"]!=c["id"] or r["prompt_tokens"]!=len(nano.prompt_ids(tok,c["prompt"],limit)):
            raise ValueError("Changed order or token count")
        if r["route"]=="inherit":
            if set(r)!=fields:
                raise ValueError("Inherited answer cannot be replaced")
            continue
        if (r["route"]!="span" or set(r)!=fields|{"before","after"}
                or r["before"]["route"]!="fallback" or r["after"]["route"]!="span"):
            raise ValueError("Missing response or replaced direct answer")
        for result in (r["before"],r["after"]):
            n = result["generation_tokens"]
            if (not isinstance(result["answer"],str) or type(n) is not int or not 1<=n<=limit
                    or result["finish_reason"] not in ("stop","length")
                    or result["finish_reason"]=="length" and n!=limit):
                raise ValueError("Invalid completion")
        if not r["after"]["answer"].strip() or r["after"]["answer"] not in c["prompt"]:
            raise ValueError("Untraceable span")
        if "previous" in c and r["before"]["answer"]!=c["previous"]:
            raise ValueError("Changed 2.3 blind control")


def review_items(packet,rows):
    for key,c,r in prior.changed(packet,rows):
        if "previous" in c and c["previous"]!=r["after"]["answer"]:
            yield key,c,r


def anonymous(items,order):
    result = []
    for i,((_,c,r),keys) in enumerate(zip(items,order,strict=True),1):
        if sorted(keys)!=["after","before"]:
            raise ValueError("Invalid blind order")
        result.append(dict(id=i,prompt=c["prompt"],criteria=c["criteria"],
                           A=r[keys[0]]["answer"],B=r[keys[1]]["answer"]))
    return result


def blind_grades(items,order,ratings):
    result = {}
    if not isinstance(ratings,list):
        raise ValueError("Expected a list of anonymous ratings")
    for i,((key,_,_),keys,rating) in enumerate(zip(items,order,ratings,strict=True),1):
        if (not isinstance(rating,dict) or set(rating)-{"id","A","B","note"}
                or type(rating.get("id")) is not int or rating["id"]!=i
                or not isinstance(rating.get("note",""),str)
                or any(type(rating.get(x)) is not bool for x in "AB")):
            raise ValueError("Invalid anonymous ratings")
        result[key] = {arm:rating[label] for arm,label in zip(keys,"AB",strict=True)}
    return result


def collect():
    if any(p.exists() for p in (PINS,FIRST,BLIND,RATINGS,VERDICTS,REPORT)):
        raise FileExistsError("Retention collection already started")
    packet,groups = inputs()
    stamp = identity(packet,groups)
    rows = runner.invoke(sys.modules[__name__],packet,"worker")
    validate(packet,rows)
    raw_ids = measure_raw(groups)
    raw_results(raw_ids)
    items = list(review_items(packet,rows))
    order = [SystemRandom().sample(("before","after"),2) for _ in items]
    if stamp!=identity(packet,groups):
        raise ValueError("Changed model or protocol")
    controls.CACHE.mkdir(mode=0o700,parents=True,exist_ok=True)
    save(FIRST,dict(rows=rows,raw=raw_ids,order=order))
    pins = dict(identity=stamp,first=digest(FIRST),pending=len(items))
    if items:
        save(BLIND,anonymous(items,order))
        pins["blind"] = digest(BLIND)
        print("Independent blind grading required",len(items),BLIND,flush=True)
    save(PINS,pins)
    print("Integrated decisions",len(rows),"awaiting blind review",len(items),flush=True)


def frozen():
    packet,groups = inputs()
    pins = json.loads(PINS.read_text())
    if pins["identity"]!=identity(packet,groups):
        raise ValueError("Changed retention protocol")
    record = json.loads(public_worker.verified(FIRST,pins["first"]))
    validate(packet,record["rows"])
    items = list(review_items(packet,record["rows"]))
    blind = anonymous(items,record["order"])
    if len(items)!=pins["pending"] or items and blind!=json.loads(public_worker.verified(BLIND,pins["blind"])):
        raise ValueError("Changed blind review")
    return packet,record,items


def automatic(packet,rows):
    changes = [(k,c,r) for k,c,r in prior.changed(packet,rows) if "previous" not in c]
    probes = {}
    if any(c["group"]=="previous_dev" and c.get("kind")=="program" for _,c,_ in changes):
        probes = prior.nano21_language.development(prior.pilot.parent_data()["dev"])
    return {k:{arm:prior.grade(c,r[arm],probes) for arm in ("before","after")} for k,c,r in changes}


def summarize(packet,record,verdicts,blind,ratings):
    groups = {k:dict(total=count,rerouted=0,gains=0,losses=0,pending=0) for k,count in SIZES.items()}
    remaining = verdicts.copy()
    for key,c,r in prior.changed(packet,record["rows"]):
        group = groups[c["group"]]
        group["rerouted"] += 1
        if "previous" in c:
            if c["previous"]==r["after"]["answer"]:
                continue
            votes = blind[key]
            # Preserve the original blind judgment even in a rater disagreement.
            # Require resolution before the result can support promotion.
            group["pending"] += votes["before"]!=c["passed"]
            votes = dict(before=c["passed"],after=votes["after"])
        else:
            votes = remaining.pop(key,None)
            if (not isinstance(votes,dict) or set(votes)!={"before","after"}
                    or any(type(v) is not bool for v in votes.values())):
                raise ValueError("Incomplete retention verdict")
        group["gains"] += votes["after"] and not votes["before"]
        group["losses"] += votes["before"] and not votes["after"]
    if remaining:
        raise ValueError("Unused retention verdicts")
    totals = {k:sum(group[k] for group in groups.values()) for k in ("total","rerouted","gains","losses","pending")}
    return dict(**totals,groups=groups,raw=raw_results(record["raw"]),first=digest(PINS),
                verdicts=digest(VERDICTS),reviewed=len(blind),ratings=ratings)


def assess(grade=False):
    if grade and (VERDICTS.exists() or REPORT.exists()):
        raise FileExistsError("Do not execute submissions twice")
    packet,record,items = frozen()
    old = {} if grade else json.loads(REPORT.read_text())
    if items and not RATINGS.exists():
        raise ValueError(f"Pending independent review of {len(items)} responses in {BLIND}")
    sha = digest(RATINGS) if items and grade else old.get("ratings")
    ratings = json.loads(public_worker.verified(RATINGS,sha)) if items else []
    blind = blind_grades(items,record["order"],ratings)
    if grade:
        stamp = digest(PINS)
        verdicts = automatic(packet,record["rows"])
        if stamp!=digest(PINS) or (items and sha!=digest(RATINGS)):
            raise ValueError("Changed first answers or ratings during grading")
        save(VERDICTS,verdicts)
    verdicts = json.loads(public_worker.verified(VERDICTS,digest(VERDICTS) if grade else old["verdicts"]))
    result = summarize(packet,record,verdicts,blind,sha)
    if grade:
        save(REPORT,result)
    elif result!=old:
        raise ValueError("Changed retention report")
    return result


def read():
    return assess()


if __name__=="__main__":
    if WORKER:
        json.dump(worker(json.load(sys.stdin)),sys.stdout)
    elif sys.argv[1:]==["collect"]:
        collect()
    elif sys.argv[1:] in ([],["grade"]):
        print(json.dumps(assess(grade=bool(sys.argv[1:])),indent=2))
    else:
        raise SystemExit("Expected collect, grade or no arguments for recount")
