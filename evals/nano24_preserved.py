"""Post-trial protected replay. Keep original results and new confirmation separate."""
from collections import Counter
import json
from pathlib import Path
from secrets import SystemRandom
import sys

from evals import nano18_controls as runner, nano24_collect as first, nano24_controls as controls
from evals import nano24_grades as grades, nano24_retention as retention, public, public_worker, unseen22
from evals.nano12_controls import save
from model.nano import __main__ as nano
from model.nano11.sources import digest

REPORT = Path(__file__).with_suffix(".json")
PINS = REPORT.with_name("nano24_preserved_first.json")
FIRST = controls.CACHE/"preserved-first.json"
VERDICTS = controls.CACHE/"preserved-grades.json"
BLIND = controls.CACHE/"preserved-anonymous.json"
RATINGS = controls.CACHE/"preserved-ratings.json"
BASE, KEY, QWEN = controls.BASE, "axiom-nano-2.4-preserved", controls.QWEN
PUBLIC = ("holdout","code","expanded")
FIELDS = {"route","answer","generation_tokens","finish_reason"}


def inputs():
    from evals import nano24_confirm_controls as confirm
    groups = first.packets()
    packet,_ = retention.inputs()
    cases = confirm.cases()
    if ({k:len(v) for k,v in groups.items()}!=grades.SIZES
            or Counter(c["group"] for c in packet)!=retention.SIZES
            or len(cases)!=40 or len({c["id"] for c in cases})!=40
            or len({c["pair"] for c in cases})!=20
            or any(a["pair"]!=b["pair"] or a["expected"]==b["expected"]
                   for a,b in zip(cases[::2],cases[1::2],strict=True))
            or any(c["suite"]!="instruction" or c["form"]!="literal"
                   or not c["id"].startswith("confirmation-") for c in cases)):
        raise ValueError("Incomplete protected comparison")
    return groups,packet,cases


def identity(data):
    from evals import nano24_confirm_controls as confirm, nano24_replay as replay
    from model.nano24 import preserved
    preserved.verify()
    confirm.read()
    paths = [Path(m.__file__) for m in (confirm,replay,preserved,runner,grades,first,retention,
                                        retention.prior,controls,grades.previous,unseen22)]
    paths.extend([Path(__file__),confirm.PINS,preserved.PIN,controls.PINS,first.PINS,
                  grades.REPORT,grades.GRADES,retention.PINS,retention.REPORT,grades.previous.REPORT])
    return dict(packet=public.digest(data),files={str(p.relative_to(public_worker.ROOT)):digest(p)
                                                 for p in paths})


def validate(cases,rows,*,confirmation=False):
    tok = nano.Tokenizer()
    for c,r in zip(cases,rows,strict=True):
        cap = 160 if str(c["id"]).startswith("rephrased-") else 384
        changed = r["route"]=="grounded"
        fields = {"id","route","prompt_tokens"}
        if changed or confirmation:
            fields.add("before")
        if changed:
            fields.add("after")
        if (r["id"]!=c["id"] or set(r)!=fields or r["route"] not in ("inherit","grounded")
                or r["prompt_tokens"]!=len(nano.prompt_ids(tok,c["prompt"],cap))):
            raise ValueError("Changed prompt, order or route")
        for arm in fields & {"before","after"}:
            row = r[arm]
            n = row["generation_tokens"]
            if (set(row)!=FIELDS or type(n) is not int or not 1<=n<=cap
                    or not isinstance(row["answer"],str) or row["finish_reason"] not in ("stop","length")
                    or row["finish_reason"]=="length" and (changed or n!=cap)):
                raise ValueError("Invalid response budget or stop")
        if changed:
            before,after = r["before"],r["after"]
            if (before["route"]!="fallback" or after["route"]!="grounded"
                    or not after["answer"].strip() or after["answer"] not in c["prompt"]
                    or after["generation_tokens"]!=len(tok.encode(after["answer"]))+1
                    or before["generation_tokens"]+after["generation_tokens"]>cap
                    or "previous" in c and before["answer"]!=c["previous"]
                    or c.get("suite") in grades.previous.CODE):
                raise ValueError("Invalid replacement, budget, prior answer or code path")


def verify_rows(data,record):
    groups,packet,confirmation = data
    if set(groups)!=set(record["groups"]):
        raise ValueError("Missing protected group")
    for k,cases in groups.items():
        validate(cases,record["groups"][k])
    validate(packet,record["retention"])
    validate(confirmation,record["confirmation"],confirmation=True)
    return list(retention.review_items(packet,record["retention"]))


def collect():
    from evals import nano24_replay as replay
    if any(p.exists() for p in (FIRST,PINS,BLIND,RATINGS,VERDICTS,REPORT)):
        raise FileExistsError("Protected replay already started")
    data = inputs()
    stamp = identity(data)
    groups,packet,confirmation = data
    requests = [c for group in groups.values() for c in group]+packet+confirmation
    rows = runner.invoke(replay,requests)
    if len(rows)!=len(requests):
        raise ValueError("Missing decisions")
    i = 0
    record = dict(groups={})
    for name,cases in groups.items():
        record["groups"][name] = rows[i:i+len(cases)]
        i += len(cases)
    record["retention"] = rows[i:i+len(packet)]
    record["confirmation"] = rows[i+len(packet):]
    items = verify_rows(data,record)
    record["order"] = [SystemRandom().sample(("before","after"),2) for _ in items]
    if identity(data)!=stamp:
        raise ValueError("Changed replay inputs")
    save(FIRST,record)
    pins = dict(identity=stamp,first=digest(FIRST),pending=len(items))
    if items:
        save(BLIND,retention.anonymous(items,record["order"]))
        pins["blind"] = digest(BLIND)
    save(PINS,pins)
    print("Protected replay",len(rows),"pending independent ratings",len(items),flush=True)


def match(cases,rows,baseline):
    for c,r,b in zip(cases,rows,baseline,strict=True):
        if (c["id"]!=b["id"] or b["prompt_tokens"]!=r["prompt_tokens"]
                or "before" in r and any(r["before"][k]!=b[k] for k in FIELDS)):
            raise ValueError("Previous model did not reproduce its sealed answer")


def compare(name,cases,rows,parents):
    """Use archived verdicts on unchanged decisions. Never execute changed code."""
    baseline = parents[0]["cases"]
    match(cases,rows,baseline)
    decisions = [dict(id=r["id"],prompt_tokens=r["prompt_tokens"],**r["after"]) if "after" in r else
                 dict(id=r["id"],prompt_tokens=r["prompt_tokens"],route="inherit") for r in rows]
    score = grades.fresh_score if name in (*grades.FRESH,"confirmation") else grades.previous.score
    candidate = score(name,cases,KEY,decisions,{},baseline)
    arms = [parents[0],candidate,*parents[1:]]
    for arm in arms:
        grades.gate.recount(cases,arm,regrade=False)
    result = dict(total=len(cases),counts={arm["model"]:arm["passed"] for arm in arms},
                  rerouted=sum("after" in r for r in rows),**grades.delta(baseline,candidate["cases"]))
    if name in (*grades.FRESH,"confirmation",*grades.previous.PAIRED,*grades.DEV):
        result["complete"] = {arm["model"]:sum(r["passed"] for r in grades.nano19.paired_cases(arm["cases"]))
                              for arm in arms}
    return result


def primary(groups,actions):
    parents = grades.baselines(groups)
    summary = json.loads(grades.REPORT.read_text())
    pins = json.loads(grades.GRADES.read_text())
    if pins["files"]!=grades.evidence() or summary["files"][grades.GRADES.name]!=digest(grades.GRADES):
        raise ValueError("Changed original verdicts")
    saved = json.loads(public_worker.verified(grades.VERDICTS,pins["sha256"]))
    results = {}
    for name,cases in groups.items():
        arms = parents[name][:2]
        if name in grades.FRESH:
            arms = [grades.fresh_score(name,cases,a["model"],a["cases"],saved) for a in arms]
        result = compare(name,cases,actions[name],arms)
        if any(summary[name]["counts"][a["model"]]!=a["passed"] for a in arms):
            raise ValueError("Previous comparison changed")
        results[name] = result
    return results


def confirmation(cases,rows):
    from evals import nano24_confirm_controls as confirm
    arms = confirm.read()
    if [a["model"] for a in arms]!=[BASE,QWEN]:
        raise ValueError("Wrong confirmation controls")
    parents = [grades.fresh_score("confirmation",cases,a["model"],a["cases"],{}) for a in arms]
    result = compare("confirmation",cases,rows,parents)
    result["vs_parent"] = {k:result[k] for k in ("gains","losses")}
    return result


def summarize(groups,packet,rows,verdicts,blind):
    additional = {k:dict(total=n,rerouted=0,gains=0,losses=0,pending=0) for k,n in retention.SIZES.items()}
    remaining = verdicts.copy()
    for key,c,r in retention.prior.changed(packet,rows):
        group = additional[c["group"]]
        group["rerouted"] += 1
        if "previous" in c:
            if c["previous"]==r["after"]["answer"]:
                continue
            group["pending"] += blind[key]["before"]!=c["passed"]
            before,after = c["passed"],blind[key]["after"]
        else:
            votes = remaining.pop(key)
            before,after = votes["before"],votes["after"]
        if type(before) is not bool or type(after) is not bool:
            raise ValueError("Invalid retention verdict")
        group["gains"] += after and not before
        group["losses"] += before and not after
    if remaining or set(groups)&set(additional):
        raise ValueError("Unmatched earlier checks")
    combined = {**groups,**additional}
    totals = {k:sum(v.get(k,0) for v in combined.values()) for k in ("total","rerouted","gains","losses","pending")}
    public_scores = {k:sum(groups[name]["counts"][k] for name in PUBLIC) for k in (BASE,KEY,QWEN)}
    return dict(**totals,groups=combined,public=public_scores)


def criteria(result):
    check = result["confirmation"]
    return dict(preserved=result["losses"]==0 and result["pending"]==0,
                tasks=check["counts"][KEY]>check["counts"][BASE],
                pairs=check["complete"][KEY]>check["complete"][BASE])


def assess(grade=False):
    if grade and (VERDICTS.exists() or REPORT.exists()):
        raise FileExistsError("Do not repeat grading")
    data = inputs()
    groups,packet,cases = data
    stamp = digest(PINS)
    pins = json.loads(PINS.read_text())
    if pins["identity"]!=identity(data):
        raise ValueError("Different replay inputs")
    record = json.loads(public_worker.verified(FIRST,pins["first"]))
    items = verify_rows(data,record)
    if len(items)!=pins["pending"] or items and retention.anonymous(items,record["order"])!=json.loads(
            public_worker.verified(BLIND,pins["blind"])):
        raise ValueError("Changed review packet")
    old = {} if grade else json.loads(REPORT.read_text())
    sha = digest(RATINGS) if grade and items else old.get("ratings")
    ratings = json.loads(public_worker.verified(RATINGS,sha)) if items else []
    blind = retention.blind_grades(items,record["order"],ratings)
    fresh = confirmation(cases,record["confirmation"])
    if grade:
        results = primary(groups,record["groups"])
        decisions = retention.automatic(packet,record["retention"])
        if (digest(PINS)!=stamp or identity(data)!=pins["identity"] or items and digest(RATINGS)!=sha):
            raise ValueError("Changed records while grading")
        save(VERDICTS,dict(primary=results,retention=decisions))
    checksum = digest(VERDICTS) if grade else old["verdicts"]
    verdicts = json.loads(public_worker.verified(VERDICTS,checksum))
    result = summarize(verdicts["primary"],packet,record["retention"],verdicts["retention"],blind)
    result.update(first=stamp,ratings=sha,verdicts=checksum,confirmation=fresh)
    result["criteria"] = criteria(result)
    result["eligible_for_confirmation"] = all(result["criteria"].values())
    if grade:
        save(REPORT,result)
    elif old!=result:
        raise ValueError("Changed protected assessment")
    return result


def read():
    return assess()


if __name__=="__main__":
    if sys.argv[1:]==["collect"]:
        collect()
    elif sys.argv[1:] in ([],["grade"]):
        print(json.dumps(assess(grade=bool(sys.argv[1:])),indent=2))
    else:
        raise SystemExit("Expected collect, grade or no arguments for recount")
