"""Score sealed first answers. Run python -m evals.nano29 --grade once, then omit
--grade for offline recounts. Only the first command may execute public submissions.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from evals import nano28 as prior, nano29_refs as refs, nano29_worker as worker
from evals.nano12_controls import save
from evals.nano28 import execution, grades, public, public_worker
from model.nano11.sources import digest

REPORT = Path(__file__).with_name("nano29_results.json")
VERDICTS = refs.CACHE / "verdicts.json"
BASE, KEY = worker.RAW, worker.KEY
PUBLIC = refs.OLD.PUBLIC
NEW = ("fresh", "confirm")
OLD = ("old_fresh", "old_confirm", "old_transfer")
MODELS = (BASE, KEY, *refs.PEERS, refs.QWEN)
MIXED = ("extraction", "calculation")


def check_pairs(cases):
    if not cases or len({c["pair"] for c in cases}) * 2 != len(cases):
        raise ValueError("Incomplete pairs")
    for a, b in zip(cases[::2], cases[1::2], strict=True):
        if (a["pair"] != b["pair"] or a["expected"] == b["expected"]
                or (a["task"], b["task"]) not in (MIXED, ("language", "language"), ("code", "code"))):
            raise ValueError("Mismatched contrast pair")


def submissions(tasks, arms):
    """Validate the whole matrix before any public code reaches the sandbox."""
    sizes = dict(refs.OLD.public_set.SIZES, fresh=80, confirm=80,
                 old_fresh=160, old_confirm=80, old_transfer=120)
    if ({k:len(v) for k,v in tasks.items()} != sizes or set(arms) != set(MODELS)
            or any(set(arms[k]) != (set(tasks) if k in (BASE, KEY) else set(PUBLIC + NEW))
                   for k in MODELS)):
        raise ValueError("Incomplete comparison")
    allowed = dict(holdout=grades.holdout18.SUITES, code=grades.holdout18_code.SUITES,
                   expanded=public.SUITES)
    items = {}
    for name, cases in tasks.items():
        if len({c["id"] for c in cases}) != len(cases):
            raise ValueError("Repeated case")
        if name in PUBLIC:
            if {c["suite"] for c in cases} != set(allowed[name]):
                raise ValueError("Missing or unexpected public suite")
        else:
            check_pairs(cases)
            if any(c["suite"] != "instruction" or c["form"] != "literal"
                   or not isinstance(c["expected"], str) or not c["expected"].strip() for c in cases):
                raise ValueError("Expected literal answer keys")
            if name in NEW and Counter(c["task"] for c in cases) != dict(
                    language=40, extraction=12, calculation=12, code=16):
                raise ValueError("Unmatched independent sample")
        for model in MODELS[:2] if name in OLD else MODELS:
            rows = arms[model][name]
            refs.previous.validate(cases, dict(model=model, cases=rows), model)
            for case, row, base in zip(cases, rows, arms[BASE][name], strict=True):
                if (type(row["prompt_tokens"]) is not int or type(row["generation_tokens"]) is not int
                        or model != refs.QWEN and row.get("route") != "language"
                        or model == KEY and row["prompt_tokens"] != base["prompt_tokens"]):
                    raise ValueError("Unmatched prompts or invalid raw response")
                if name in PUBLIC and case["suite"] in grades.nano19.CODE:
                    token = grades.nano19.sandbox_key(name, model, case, row)
                    items[token] = name, case, row["answer"]
    if len(items) != 46 * len(MODELS):
        raise ValueError("Incomplete public code submissions")
    return items


def compare(cases, rows, paired=False):
    ids = [c["id"] for c in cases]
    if not ids or any([r["id"] for r in group] != ids for group in rows.values()):
        raise ValueError("Misaligned response rows")
    result = dict(total=len(ids), counts={k:sum(r["passed"] for r in v) for k,v in rows.items()})
    if paired:
        check_pairs(cases)
        pairs = {k:grades.nano19.paired_cases(v) for k,v in rows.items()}
        for group in pairs.values():
            for row, c in zip(group, cases[::2], strict=True):
                row["id"] = c["pair"]
        result.update(pairs=len(ids)//2, complete={k:sum(r["passed"] for r in v) for k,v in pairs.items()})

    def change(left):
        delta = grades._change(rows[left], rows[KEY], cluster=paired, track=left==BASE)
        if paired:
            delta["paired"] = grades._change(pairs[left], pairs[KEY], track=left==BASE)
        return delta

    return dict(**result, raw=change(BASE), vs={k:change(k) for k in rows if k not in (BASE, KEY)})


def literal(cases, answers):
    """No extraction, code execution, case folding or numeric normalization."""
    return [dict(id=c["id"], suite=c["suite"], passed=r["answer"].strip()==c["expected"])
            for c,r in zip(cases, answers, strict=True)]


def retention_summary(run, sizes):
    before, after = run["before"], run["after"]
    if set(before) != set(sizes) or set(after) != set(sizes) or sum(sizes.values()) != 2176:
        raise ValueError("Unmatched historical groups")
    groups = {}
    for name, n in sizes.items():
        for ids in (before[name], after[name]):
            if ids != sorted(set(ids)) or any(type(i) is not int or not 0 <= i < n for i in ids):
                raise ValueError("Invalid retention indices")
        a, b = set(before[name]), set(after[name])
        groups[name] = dict(total=n, before=len(a), after=len(b), gains=len(b-a),
                            losses=len(a-b), lost_ids=sorted(a-b))
    counts = {k:sum(g[k] for g in groups.values()) for k in ("total","before","after","gains","losses")}
    lengths = run["lengths"]
    if (not lengths or any(type(n) is not int or n <= 0 for n in lengths)
            or any(len(run[k]) != len(lengths) or any(
                type(v) not in (int,float) or not math.isfinite(v) or v < 0 for v in run[k])
                for k in ("original", "updated"))):
        raise ValueError("Invalid held-out text likelihoods")
    targets = sum(lengths)
    prose = dict(rows=len(lengths), targets=targets, before=sum(run["original"])/targets,
                 after=sum(run["updated"])/targets)
    return dict(groups=groups, prose=prose, **counts)


def score(tasks, arms, retention, votes):
    """No sandbox calls. Every model-specific code verdict must already be available."""
    items = submissions(tasks, arms)
    if set(votes) != set(items) or any(type(v) is not bool for v in votes.values()):
        raise ValueError("Incomplete execution verdicts")
    remaining = votes.copy()
    groups = {}
    for name, cases in tasks.items():
        groups[name] = {}
        for model in MODELS[:2] if name in OLD else MODELS:
            rows = arms[model][name]
            if name in PUBLIC:
                graded = grades.nano23_grades.score(name, cases, model, rows, remaining)
                grades.gate.recount(cases, graded, regrade=False)
                groups[name][model] = graded["cases"]
            else:
                groups[name][model] = literal(cases, rows)
        if name in PUBLIC:
            for row_group in zip(*groups[name].values(), strict=True):
                known = {}
                for row in row_group:
                    if known.setdefault(row["answer"], row["passed"]) != row["passed"]:
                        raise ValueError("Conflicting identical submissions")
    if remaining:
        raise ValueError("Unused execution verdicts")

    def subset(names, *, paired=False, suite=None, kinds=None):
        selected = [(name,i,c) for name in names for i,c in enumerate(tasks[name])
                    if (suite is None or c["suite"] == suite) and (kinds is None or c["task"] in kinds)]
        return compare([c for _,_,c in selected],
                       {k:[groups[name][k][i] for name,i,_ in selected] for k in groups[names[0]]}, paired)

    scores = dict(public=subset(PUBLIC), categories={s:subset(PUBLIC, suite=s) for s in public.SUITES})
    for name in NEW + OLD:
        summary = subset([name], paired=True)
        kinds = sorted({c["task"] for c in tasks[name]})
        summary["tasks"] = {t:subset([name], paired=t not in MIXED, kinds=(t,)) for t in kinds}
        summary["mixed"] = subset([name], paired=True, kinds=MIXED)
        scores[name] = summary
    sizes = {k:len(v) for k,v in refs.OLD.raw_rows().items()}
    history = retention_summary(retention, sizes)
    checks = dict(public_gain=scores["public"]["raw"]["delta_pp"] > 0,
                  replicated_gain=all(scores[k]["raw"]["delta_pp"] > 0 for k in NEW),
                  no_lost_successes=all(not scores[k]["raw"]["losses"] for k in ("public", *NEW, *OLD)),
                  retention=not history["losses"],
                  prose_preserved=history["prose"]["after"]<=history["prose"]["before"])
    return dict(scores=scores, retention=history, checks=checks)


def assess(grade=False):
    from evals import nano29_collect as collect

    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    if tuple(collect.MODELS) != MODELS:
        raise ValueError("Different comparison arms")
    expected = None if grade else json.loads(REPORT.read_text())
    first = digest(collect.PINS)
    modules = (collect, refs, execution, grades, grades.nano23_grades, grades.nano19, grades.gate,
               grades.holdout18, grades.holdout18_code, public, public_worker, *public.SUITES.values())
    paths = [Path(m.__file__) for m in modules] + [Path(__file__), prior.REPORT,
             public_worker.ROOT / "src/axiom/tools/checks.py"]

    def evidence():
        return {p.name:digest(p) for p in paths}

    files = evidence()
    if not grade and (expected["first"] != first or expected["files"] != files):
        raise ValueError("Changed first record or grading procedure")
    tasks, arms, retention = collect.read()
    items = submissions(tasks, arms)
    identity = dict(first=first, files=files, submissions=public.digest(items))
    if grade and not VERDICTS.exists():
        print("Grading", len(items), "public submissions in isolation", flush=True)
        save(VERDICTS, dict(identity=identity, **execution.verdicts(items)))
    sha = digest(VERDICTS) if grade else expected["verdicts"]
    cache = json.loads(public_worker.verified(VERDICTS, sha))
    if cache["identity"] != identity or cache["distinct"] != len({public.digest(v) for v in items.values()}):
        raise ValueError("Unmatched sandbox evidence")
    result = score(tasks, arms, retention, cache["answers"])
    prior_record = json.loads(prior.REPORT.read_text())
    previous = prior_record["scores"]
    archived = json.loads(public_worker.verified(prior.VERDICTS,prior_record["verdicts"]))["answers"]
    # Equal totals can conceal opposite changes on individual submissions.
    for k in (BASE,refs.QWEN):
        for group in PUBLIC:
            for case,row in zip(tasks[group],arms[k][group],strict=True):
                if case["suite"] in grades.nano19.CODE:
                    key = grades.nano19.sandbox_key(group,k,case,row)
                    if archived.get(key) is not cache["answers"][key]:
                        raise ValueError("Changed historical code verdict")
    for k in (BASE, refs.QWEN):
        for group in ("public", *public.SUITES):
            a,b = (result["scores"], previous) if group=="public" else (
                result["scores"]["categories"], previous["categories"])
            if a[group]["counts"][k] != b[group]["counts"][k]:
                raise ValueError("Public reference changed")
    for name in NEW:
        if result["scores"]["old_"+name]["counts"][BASE] != previous[name]["counts"][BASE]:
            raise ValueError("Changed historical sample")
    if first != digest(collect.PINS) or evidence() != files or digest(VERDICTS) != sha:
        raise ValueError("Evidence changed during scoring")
    record = dict(first=first, files=files, verdicts=sha, submissions=len(items),
                  distinct=cache["distinct"], **result)
    if grade:
        save(REPORT, record)
    if json.loads(REPORT.read_text()) != record:
        raise ValueError("Different recount")
    for name in ("public", *NEW, *OLD):
        print(name, result["scores"][name]["counts"])
    print(result["checks"])
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grade", action="store_true", help="grade sealed submissions once")
    assess(parser.parse_args().grade)
