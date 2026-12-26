"""Paired first-answer comparisons. Only grade() can execute submitted code."""
from collections import Counter, defaultdict

from evals import holdout18, holdout18_code, nano11_gate as gate, nano19
from evals import nano23_grades, nano24_controls, nano24_grades, nano24_raw, public, unseen22
from evals.nano26_controls import QWEN
from evals.nano26_worker import BASE, KEY, OLD, PARENT, RAW

MODELS = (BASE, KEY, OLD, RAW, PARENT, QWEN)
FRESH = dict(instruction=100, implementation=100, reading=200)
COMPARISONS = dict(integrated=(BASE, KEY), integrated_vs_qwen=(QWEN, KEY),
                   raw=(OLD, RAW), raw_vs_retained=(PARENT, RAW), raw_vs_qwen=(QWEN, RAW))


def _validate(groups, arms):
    if ({k: len(v) for k, v in groups.items()} != {**nano24_raw.SIZES, **FRESH}
            or set(arms) != set(MODELS) or any(set(v) != set(groups) for v in arms.values())):
        raise ValueError("Incomplete six-model comparison")
    if (len({c["id"] for rows in groups.values() for c in rows}) != sum(map(len, groups.values()))
            or sorted(Counter(c["cell"] for c in groups["reading"]).values()) != [50]*4):
        raise ValueError("Repeated ID or incomplete reading cells")
    for name, cases in groups.items():
        if name in FRESH:
            suite = "implementation" if name == "implementation" else "instruction"
            if (any(c["suite"] != suite for c in cases)
                    or len({c["pair"] for c in cases}) != len(cases)//2
                    or any(a["pair"] != b["pair"] or name == "reading" and a["cell"] != b["cell"]
                           for a, b in zip(cases[::2], cases[1::2], strict=True))):
                raise ValueError("Broken or cross-cell pair")
        else:
            allowed = dict(holdout=holdout18.SUITES, code=holdout18_code.SUITES, expanded=public.SUITES)
            if {c["suite"] for c in cases} != set(allowed[name]):
                raise ValueError("Missing or unexpected public category")
        for model in MODELS:
            rows = arms[model][name]
            nano24_controls.validate(cases, dict(model=model, cases=rows), model)
            for row, ref in zip(rows, arms[BASE][name], strict=True):
                if (type(row["prompt_tokens"]) is not int or type(row["generation_tokens"]) is not int
                        or model != QWEN and row["prompt_tokens"] != ref["prompt_tokens"]
                        or model in (OLD, RAW, PARENT) and row.get("route") != "language"):
                    raise ValueError("Unmatched prompt or invalid raw route")


def submissions(groups, arms):
    """Return a model-specific key for every isolated verdict, including identical answers."""
    _validate(groups, arms)
    items = {}
    for name, cases in groups.items():
        for model in MODELS:
            for case, row in zip(cases, arms[model][name], strict=True):
                if case["suite"] in nano19.CODE:
                    key = nano19.sandbox_key(name, model, case, row)
                    items[key] = (name, case, row["answer"])
    if len(items) != (46 + FRESH["implementation"]) * len(MODELS):
        raise ValueError("Incomplete code submissions")
    return items


def grade(name, case, answer):
    """One isolated verdict. Propagate failures to start the sandbox."""
    if name == "implementation" and case["suite"] == name:
        grader = unseen22
    elif name == "code" and case["suite"] in holdout18_code.SUITES:
        grader = holdout18_code
    elif name == "expanded" and case["suite"] in public.SUITES and case["suite"] in nano19.CODE:
        grader = public.SUITES[case["suite"]]
    else:
        raise ValueError("Expected an isolated code submission")
    verdict = grader.grade(case, answer)
    if type(verdict) is not bool:
        raise ValueError("Invalid code verdict")
    return verdict


def _interval(differences, total):
    """Paired percentile bootstrap, enumerating sum frequencies without Monte Carlo noise.

    Each draw is a whole contrast pair for fresh samples, a question for public samples.
    A point interval for identical differences says nothing about unobserved cases.
    """
    frequencies = Counter(differences)
    ways = {0: 1}
    for _ in differences:
        sums = defaultdict(int)
        for delta, count in frequencies.items():
            for offset, weight in ways.items():
                sums[offset + delta] += count * weight
        ways = sums
    size = len(differences) ** len(differences)

    def percentile(numerator):
        cumulative = 0
        for value in sorted(ways):
            cumulative += ways[value]
            if 40 * cumulative >= numerator * size:
                return round(100 * value / total, 4)
    return [percentile(1), percentile(39)]


def _change(before, after, *, cluster=False, track=False):
    """Individual transitions plus a two-sided exact sign test on non-tied units."""
    differences = [b["passed"] - a["passed"] for a, b in zip(before, after, strict=True)]
    result = dict(gains=differences.count(1), losses=differences.count(-1),
                  delta_pp=round(100 * sum(differences) / len(before), 4))
    if track:
        result["lost_ids"] = [a["id"] for a, d in zip(before, differences, strict=True) if d < 0]
    if cluster:
        # A gain offset by a loss within the same pair is a tied unit.
        differences = [a + b for a, b in zip(differences[::2], differences[1::2], strict=True)]
        left = [dict(a, passed=d < 0) for a, d in zip(before[::2], differences, strict=True)]
        right = [dict(b, passed=d > 0) for b, d in zip(after[::2], differences, strict=True)]
        test = gate.paired(left, right)
        result.update(unit_gains=test["wins"], unit_losses=test["losses"])
    else:
        test = gate.paired(before, after)
    return dict(**result, p=test["p"], ci95_pp=_interval(differences, len(before)))


def _report(items, *, paired=False):
    rows = {k: [answers[k] for _, answers in items] for k in MODELS}
    suites = {k: Counter() for k in MODELS}
    for case, answers in items:
        for model, answer in answers.items():
            suites[model][case["suite"]] += answer["passed"]
    result = dict(total=len(items), counts={k: sum(s.values()) for k, s in suites.items()},
                  suites={k: dict(s) for k, s in suites.items()})
    if paired:
        pairs = {k: nano19.paired_cases(v) for k, v in rows.items()}
        for group in pairs.values():
            for row, (case, _) in zip(group, items[::2], strict=True):
                row["id"] = case["pair"]
        result.update(pairs=len(items)//2, complete={k: sum(r["passed"] for r in v) for k, v in pairs.items()})
    for label, (before, after) in COMPARISONS.items():
        change = _change(rows[before], rows[after], cluster=paired, track=before != QWEN)
        if paired:
            change["paired"] = _change(pairs[before], pairs[after], track=before != QWEN)
        result[label] = change
    return result


def score(groups, arms, grades):
    """Recount from sealed code verdicts and the existing text graders. Return aggregates only."""
    if set(grades) != set(submissions(groups, arms)) or any(type(v) is not bool for v in grades.values()):
        raise ValueError("Unmatched sandbox verdicts")
    remaining = grades.copy()
    samples = {}
    for name, cases in groups.items():
        scorer = nano24_grades.fresh_score if name in FRESH else nano23_grades.score
        rows = {}
        for model in MODELS:
            arm = scorer(name, cases, model, arms[model][name], remaining)
            gate.recount(cases, arm, regrade=False)
            rows[model] = arm["cases"]
        samples[name] = []
        for i, case in enumerate(cases):
            answers = {k: rows[k][i] for k in MODELS}
            votes = {}
            for r in answers.values():
                if votes.setdefault(r["answer"], r["passed"]) != r["passed"]:
                    raise ValueError("Inconsistent grades for identical answers")
            samples[name].append((case, answers))
    if remaining:
        raise ValueError("Unused code verdicts")
    known = [item for k in nano24_raw.SIZES for item in samples[k]]
    broad = samples["instruction"] + samples["implementation"]
    reading = samples["reading"]
    categories = {k: _report([x for x in known if x[0]["suite"] == k]) for k in public.SUITES}
    cells = {k: _report([x for x in reading if x[0]["cell"] == k], paired=True)
             for k in dict.fromkeys(c["cell"] for c, _ in reading)}
    return dict(public=_report(known), broad=_report(broad, paired=True),
                fresh=_report(broad + reading, paired=True), categories=categories, cells=cells,
                **{k: _report(v, paired=k in FRESH) for k, v in samples.items()})
