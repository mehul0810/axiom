"""Grade sealed Nano 2.6 results once or reproduce the comparison without running code."""
import argparse
from collections import Counter
import json
from pathlib import Path

from evals import nano26_collect as collect, nano26_history as history, nano26_grades as grades
from evals import public, public_worker
from evals.nano12_controls import save
from evals.nano26_worker import BASE, OLD, PARENT, KEY, RAW
from model.nano11.sources import digest

REPORT = Path(__file__).with_name("nano26_results.json")
VERDICTS = collect.CACHE / "grades.json"


def verdicts(items):
    answers, distinct = {}, {}
    for key, (name, case, answer) in items.items():
        # Deduplicate only when grader, test (including hidden probes) and answer match.
        signature = public.digest([name, case, answer])
        if signature not in distinct:
            distinct[signature] = grades.grade(name, case, answer)
        answers[key] = distinct[signature]
    return dict(answers=answers, distinct=len(distinct))


def criteria(scores, earlier, raw):
    if set(raw) != {PARENT, OLD}:
        raise ValueError("Missing retention reference")
    def comparison(name):
        return dict(
            reading=scores["reading"][name]["delta_pp"] > 0,
            reading_pairs=scores["reading"][name]["paired"]["delta_pp"] > 0,
            broad=scores["broad"][name]["delta_pp"] >= 0,
            broad_pairs=scores["broad"][name]["paired"]["delta_pp"] >= 0,
            public_categories=all(g[name]["delta_pp"] >= 0 for g in scores["categories"].values()),
            public_successes=scores["public"][name]["losses"] == 0,
            fresh_successes=scores["fresh"][name]["losses"] == 0)
    integrated = dict(**comparison("integrated"),
                      prior=earlier["total"] == 6029 and earlier["losses"] == earlier["pending"] == 0,
                      recovered=sorted(earlier["repaired_ids"]) == sorted(earlier["inherited_lost_ids"]))
    standalone = dict(**comparison("raw"),
                      prior=all(r["total"] == 2176 and r["losses"] == 0 for r in raw.values()),
                      retained=all(comparison("raw_vs_retained").values()))
    return dict(integrated=integrated, standalone=standalone,
                integrated_pass=all(integrated.values()), standalone_pass=all(standalone.values()),
                confirmed=False, promote=False)


def check_public(scores, previous):
    counts = scores["public"]["counts"]
    prior = json.loads(collect.old.REPORT.read_text())["public"]
    for key in (PARENT, OLD):
        if counts[key] != prior[key]:
            raise ValueError("Prior raw public results did not reproduce")
    for key in (BASE, KEY, collect.QWEN):
        actual = scores["public"]["suites"][key]
        if previous["public"][key] != counts[key] or Counter(actual) != Counter(previous["suites"][key]):
            raise ValueError("Public scores disagree with prior decision replay")


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    first = digest(collect.PINS)
    tasks, arms, raw, pins = collect.read()
    expected = {} if grade else json.loads(REPORT.read_text())
    if not grade and first != expected["first"]:
        raise ValueError("Changed first record")
    submissions = grades.submissions(tasks, arms)
    if grade and not VERDICTS.exists():
        print("Checking", len(submissions), "model-specific code submissions", flush=True)
        save(VERDICTS, dict(first=first, **verdicts(submissions)))
    sha = digest(VERDICTS) if grade else expected["verdicts"]
    cached = json.loads(public_worker.verified(VERDICTS, sha))
    if cached["first"] != first:
        raise ValueError("Mismatched code cache")
    scores = grades.score(tasks, arms, cached["answers"])
    code_path = history.path().with_name("history-code.json")
    code_sha = digest(code_path) if grade and code_path.exists() else None
    earlier = history.recount(pins["identity"], pins["history"], grade=grade and code_sha is None,
                              code_sha=code_sha if grade else expected["history"]["code_sha"])
    check_public(scores, earlier)
    record = dict(first=first, verdicts=sha, submissions=len(submissions),
                  distinct=cached["distinct"], scores=scores, history=earlier, raw=raw,
                  criteria=criteria(scores, earlier, raw))
    if (first != digest(collect.PINS) or sha != digest(VERDICTS)
            or collect.identity(tasks, {k: arms[collect.QWEN][k] for k in collect.PUBLIC}) != pins["identity"]):
        raise ValueError("Protocol changed during grading")
    if grade:
        save(REPORT, record)
    elif record != expected:
        raise ValueError("Comparison disagrees with frozen results")
    for name in ("public", "reading", "broad", "fresh"):
        print(name, scores[name]["counts"], scores[name].get("complete", ""))
    print("History", {k: earlier[k] for k in ("total", "rerouted", "gains", "losses", "pending")})
    print("Raw losses", {k: r["losses"] for k, r in raw.items()})
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("grade", "recount"))
    assess(parser.parse_args().action == "grade")
