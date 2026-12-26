"""Grade the frozen pilots. Recounts never re-execute a model submission."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from axiom.tools.checks import run_isolated

from evals import holdout18_code, nano11_gate as gate, nano19, nano21 as previous
from evals import nano21_language, nano22_collect as collect, nano22_controls as controls
from evals import public, public_worker, unseen22
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano22 import train

HERE = collect.HERE
VERDICTS = controls.CACHE/"grades.json"
GRADES = HERE/"nano22_sandbox.json"
REPORT = HERE/"nano22_results.json"
RETENTION = HERE/"nano22_retention.json"
PAIRS = dict(previous.PAIRED,blind=unseen22)
HISTORY = ("holdout","code","expanded","unseen","fresh","new")
BASE,REPEAT,DIVERSE = collect.ARMS


def same_values(output,expected):
    # Ignore dictionary insertion order. Preserve list order and JSON types.
    try:
        actual = json.loads(output)
        if output!=json.dumps(actual,allow_nan=False)+"\n":
            return False
        return json.dumps(actual,sort_keys=True)==json.dumps(expected,sort_keys=True)
    except (ValueError,RecursionError,OverflowError):
        return False


def executed(source,reference,tests):
    if len(source)>8192 or len(tests)!=10:
        return False
    fn = ast.parse(reference).body[0]
    params = [a.arg for a in fn.args.args]
    inputs,expected = zip(*tests,strict=True)
    with tempfile.TemporaryDirectory(prefix="nano-pilot-") as folder:
        root = Path(folder)
        (root/"solution.py").write_text(source)
        (root/"input.json").write_text(json.dumps([fn.name,params,inputs]))
        try:
            result = run_isolated([sys.executable,"-I","-S","-B","-c",nano21_language.CHECK],root,timeout=3)
        except subprocess.TimeoutExpired:
            return False
        except RuntimeError as exc:
            if "256 KiB of output" in str(exc):
                return False
            raise
        if result.returncode and "sandbox-exec:" in result.stdout:
            raise RuntimeError("Sandbox startup failed")
        return result.returncode==0 and same_values(result.stdout,expected)


def grade_once(groups,runs):
    if any(p.exists() for p in (VERDICTS,GRADES,REPORT)):
        raise FileExistsError("Do not rescore previous submissions")
    grades = {}
    for name,cases in groups.items():
        for arm in runs[name]:
            for c,r in zip(cases,arm["cases"],strict=True):
                if c["suite"] not in (*nano19.CODE,"dev-program"):
                    continue
                key = nano19.sandbox_key(name,arm["model"],c,r)
                if key in grades:
                    raise ValueError("Repeated submission")
                if name=="dev-program":
                    ok = r["finish_reason"]=="stop" and executed(
                        r["answer"],c["expected"],c["probes"])
                else:
                    grader = (PAIRS[name] if name in PAIRS else holdout18_code if name=="code"
                              else public.SUITES[c["suite"]])
                    ok = grader.grade(c,r["answer"])
                grades[key] = ok
    # 3 x 120 development, 5 x 20 independent, 2 x 102 previously assessed.
    if len(grades)!=664 or not all(type(v) is bool for v in grades.values()):
        raise ValueError("Missing execution decisions")
    if collect.identity(groups)!=json.loads(collect.PINS.read_text())["identity"]:
        raise ValueError("Changed graders during assessment")
    save(VERDICTS,grades)
    save(GRADES,dict(sha256=digest(VERDICTS),count=len(grades),first=digest(collect.PINS)))


def exact_name(source,expected):
    try:
        tree = ast.parse(source)
    except (SyntaxError,ValueError,RecursionError,OverflowError):
        return False
    return (len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef)
            and tree.body[0].name==ast.parse(expected).body[0].name)


def score(name,cases,arm,grades):
    if name in HISTORY:
        previous.score(name,cases,arm,grades)
    else:
        counts = Counter()
        for case,row in zip(cases,arm["cases"],strict=True):
            suite = case["suite"]
            if suite in ("implementation","dev-program"):
                ok = grades.pop(nano19.sandbox_key(name,arm["model"],case,row))
            elif name=="blind":
                ok = unseen22.grade(case,row["answer"])
            else:
                ok = row["finish_reason"]=="stop" and row["answer"]==case["expected"]
            row.update(suite=suite,passed=ok,prompt_sha256=public.digest(case["prompt"]))
            counts[suite]+=ok
        arm.update(passed=sum(counts.values()),scores=dict(counts))
    gate.recount(cases,arm,regrade=False)


def compare(name,cases,arms):
    rows = {a["model"]:a["cases"] for a in arms}
    keys = set(collect.ARMS)
    if name=="blind":
        keys.update((controls.QWEN,collect.nano21_worker.KEY))
    if set(rows)!=keys or len(rows)!=len(arms):
        raise ValueError("Incomplete model comparison")
    for items in zip(*rows.values(),strict=True):
        if len({r["prompt_tokens"] for k,r in zip(rows,items,strict=True) if k!=controls.QWEN})!=1:
            raise ValueError("Prompt mismatch")
        passed = {}
        for r in items:
            if passed.setdefault((r["answer"],r["finish_reason"]),r["passed"])!=r["passed"]:
                raise ValueError("Disagreement on identical answers")
    changes = {}
    for k in (REPEAT,DIVERSE):
        delta = gate.paired(rows[BASE],rows[k])
        changes[k] = dict(gains=delta["wins"],losses=delta["losses"])
    result = dict(total=len(cases),counts={a["model"]:a["passed"] for a in arms},
                  suites={a["model"]:a["scores"] for a in arms},versus_parent=changes)
    if name in PAIRS or name in collect.DEV:
        pairs = {k:nano19.paired_cases(v) for k,v in rows.items()}
        result["complete"] = {k:sum(r["passed"] for r in v) for k,v in pairs.items()}
        result["paired_vs_parent"] = gate.paired(pairs[BASE],pairs[DIVERSE])
    if name=="dev-program":
        result["function_names"] = {k:sum(exact_name(r["answer"],c["expected"])
            for c,r in zip(cases,v,strict=True)) for k,v in rows.items()}
    return result


def decide(record,retention):
    if ([record[k]["total"] for k in HISTORY]!=[57,16,70,48,60,40]
            or [record[k]["total"] for k in (*collect.DEV,"blind")]!=[120,120,40]):
        raise ValueError("Incorrect denominators")
    new = record["blind"]
    better = {suite:all(new["suites"][DIVERSE][suite]>new["suites"][k][suite]
                         for k in (BASE,REPEAT)) for suite in ("instruction","implementation")}
    better["pairs"] = all(new["complete"][DIVERSE]>new["complete"][k] for k in (BASE,REPEAT))
    losses = {name:record[name]["versus_parent"][DIVERSE]["losses"] for name in HISTORY}
    for k in ("familiar","earlier"):
        losses[k] = retention[DIVERSE][k]["losses"]
    return dict(improved=better,lost=losses,eligible_to_repeat=all(better.values()) and not any(losses.values()))


def assess(grade=False):
    fit = train.audit()
    groups = dict(collect.packets())
    runs = collect.read(groups,fit)
    runs["blind"].extend(controls.read())
    retention = json.loads(RETENTION.read_text())
    if (retention["fits"]!=digest(train.PIN) or retention["source"]!=digest(RETENTION.with_suffix(".py"))
            or retention["totals"]!=dict(earlier=384,familiar=1792)):
        raise ValueError("Wrong retention result")
    reference = json.loads(previous.RESULTS.read_text())
    original = previous.prior_grades(previous)
    pin = collect.nano21_worker.checked()
    previous.validate_sources(pin)
    if grade:
        grade_once(groups,runs)
    pre = json.loads(GRADES.read_text())
    grades = json.loads(public_worker.verified(VERDICTS,pre["sha256"]))
    if pre["first"]!=digest(collect.PINS) or len(grades)!=pre["count"] or len(grades)!=664:
        raise ValueError("Mismatched sandbox records")
    files = [Path(__file__),train.PIN,collect.PINS,controls.PINS,GRADES,RETENTION,previous.RESULTS]
    result = dict(files={p.name:digest(p) for p in files})
    for name,cases in groups.items():
        arms = runs[name]
        for arm in arms:
            score(name,cases,arm,grades)
        if name in HISTORY:
            for arm in previous.inputs(name,cases,pin):
                score(name,cases,arm,original)
                if arm["scores"]!=reference[name]["suites"][arm["model"]]:
                    raise ValueError("Historical scores changed")
                if arm["model"]==BASE:
                    arms.append(arm)
        result[name] = compare(name,cases,arms)
    if grades or original or result["files"]!={p.name:digest(p) for p in files}:
        raise ValueError("Incomplete or unstable evidence")
    result["decision"] = decide(result,retention["retention"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grade",action="store_true",help="one-time isolated grading")
    args = parser.parse_args()
    result = assess(args.grade)
    if not REPORT.exists():
        save(REPORT,result)
    if json.loads(REPORT.read_text())!=result:
        raise ValueError("Changed pilot report")
    print(json.dumps(result["decision"],indent=2))


if __name__=="__main__":
    main()
