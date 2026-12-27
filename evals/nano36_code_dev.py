"""Seal two pairs of Python panels. Only --grade executes unmodified submissions."""
import argparse
import json
from pathlib import Path

from evals import nano35_code_dev as old, nano36_controls as controls
from evals.nano35_code_dev import STYLES, digest, grader, normal, public, public_worker, save
from evals.nano36_controls import BASE, KEY, files
from model.nano36 import coding

MODELS = BASE, KEY
PRIOR = "15af51153982a4afb09a68e7403de72ea963480651c7a865ec844aa09dc2b45f"
REPORT = Path(__file__).with_suffix(".json")
PIN = REPORT.with_name("nano36_code_dev_first.json")
VERDICTS = controls.RUN/"coding-dev-verdicts.json"


def packet():
    cases = dict(predicate=old.packet(), composition=coding.development_cases())
    rows = cases["predicate"] + cases["composition"]
    if (len(cases["composition"]) != 48 or any(r["suite"] != "code" for r in rows)
            or len({normal(r["prompt"]) for r in rows}) != 96 or len({r["id"] for r in rows}) != 96
            or len({r["expected"] for r in rows}) != 48 or len({r["tests"] for r in rows}) != 48):
        raise ValueError("Overlapping or incomplete Python panels")
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if ((a["style"], b["style"]) != STYLES or a["expected"] != b["expected"]
                or a["tests"] != b["tests"]):
            raise ValueError("Different paired tasks")
    return cases


def previous(rows):
    report = json.loads(public_worker.verified(old.REPORT, PRIOR))
    first = json.loads(public_worker.verified(old.PIN, report["first"]))
    if first["identity"] != old.identity(rows):
        raise ValueError("Changed 3.5 development inputs")
    answers = old.responses(rows, first["identity"], False)
    verdicts = json.loads(public_worker.verified(old.RUN/"verdicts.json", report["verdicts"]))
    batches = verdicts["batches"]
    if (verdicts["first"] != report["first"] or digest(old.PIN) != report["first"]
            or report != dict(first=report["first"], verdicts=report["verdicts"],
                              **old.summarize(rows, answers, batches))):
        raise ValueError("Unmatched 3.5 verdicts")
    return answers[BASE], {k: batches[k]["decisions"][BASE] for k in STYLES}


def identity(cases):
    from model.nano35 import runtime as base
    from model.nano36 import runtime
    models = {BASE: old.worker.identity(base), KEY: old.worker.identity(runtime)}
    if models[KEY]["parent"] != models[BASE]["weights"]:
        raise ValueError("Wrong frozen parent")
    modules = (controls, controls.worker, old, grader, old.checks, coding, base, runtime)
    paths = [Path(__file__), old.PIN, old.REPORT, runtime.PIN, base.PIN, *(Path(m.__file__) for m in modules)]
    return dict(files=files(paths), models=models, cases=public.digest(cases), cap=grader.CAP,
                context=grader.CONTEXT, decoding="greedy")


def read(collect=False):
    if collect and PIN.exists():
        raise FileExistsError(PIN)
    cases = packet()
    stamp = identity(cases)
    parent, prior_votes = previous(cases["predicate"])
    first = None if collect else json.loads(PIN.read_text())
    if first is not None and first["identity"] != stamp:
        raise ValueError("Changed coding development inputs")
    runs, outputs = {}, dict(predicate={BASE: parent}, composition={})
    tokenizer = old.worker.nano.Tokenizer()
    for key in MODELS:
        names = ("composition",) if key == BASE else ("predicate", "composition")
        prompts = [dict(prompt=r["prompt"]) for name in names for r in cases[name]]
        sha = None if collect else first["runs"][key]
        # Missing evidence must never turn a recount into a new generation.
        if not collect and (type(sha) is not str or len(sha) != 64):
            raise ValueError("Missing first-response digest")
        runs[key], rows = controls.arm("coding-dev-"+key, key, prompts, stamp["models"][key], sha, grader.CAP)
        lengths = [len(old.worker.nano.prompt_ids(tokenizer, q["prompt"], grader.CAP)) for q in prompts]
        if [r["prompt_tokens"] for r in rows] != lengths:
            raise ValueError("Changed tokenization")
        for i, name in enumerate(names):
            outputs[name][key] = rows[48*i:48*(i+1)]
    seal = dict(identity=stamp, runs=runs)
    if stamp != identity(cases):
        raise ValueError("Changed models or grading inputs")
    if collect:
        save(PIN, seal)
    if seal != json.loads(PIN.read_text()):
        raise ValueError("Changed first responses")
    return cases, outputs, prior_votes, stamp


def summarize(rows, outputs, batches):
    """Use the pinned paired grader with its historical labels, then restore names."""
    labels = {BASE: old.BASE, KEY: old.KEY}
    projected = {s: dict(v, decisions={labels[k]: d for k, d in v["decisions"].items()})
                 for s, v in batches.items()}
    result = old.summarize(rows, {labels[k]: a for k, a in outputs.items()}, projected)
    result["code_status"] = {k: result["code_status"][labels[k]] for k in MODELS}
    pairs = list(zip(rows[::2], rows[1::2], strict=True))
    # The specification ID identifies a pair when both phrasings must pass.
    groups = {s: [[r] for r in rows[i::2]] for i, s in enumerate(STYLES)}
    groups.update(both=pairs, overall=[[r] for r in rows])
    for name, score in result["scores"].items():
        score["counts"] = {k: score["counts"][labels[k]] for k in MODELS}
        solved = {k: {group[0]["id"] for group in groups[name]
                      if all(batches[r["style"]]["decisions"][k][r["id"]] == "passed" for r in group)}
                  for k in MODELS}
        score.update(gained_ids=sorted(solved[KEY]-solved[BASE]), lost_ids=sorted(solved[BASE]-solved[KEY]))
        if score["gains"] != len(score["gained_ids"]) or score["losses"] != len(score["lost_ids"]):
            raise ValueError("Mismatched individual Python decisions")
    return result


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if grade else json.loads(REPORT.read_text())
    first = digest(PIN)
    if expected is not None and expected["first"] != first:
        raise ValueError("Changed first responses")
    cases, outputs, prior_votes, stamp = read()
    if grade and not VERDICTS.exists():
        batches = {name: {} for name in cases}
        for name, rows in cases.items():
            for i, style in enumerate(STYLES):
                print("Grading", name, style, flush=True)
                models = (KEY,) if name == "predicate" else MODELS
                votes = grader.grade_code(rows[i::2], {k: outputs[name][k][i::2] for k in models})
                if name == "predicate":
                    votes["decisions"][BASE] = prior_votes[style]
                batches[name][style] = votes
        save(VERDICTS, dict(first=first, batches=batches))
    sha = digest(VERDICTS) if grade else expected["verdicts"]
    evidence = json.loads(public_worker.verified(VERDICTS, sha))
    batches = evidence["batches"]
    if (evidence["first"] != first or set(batches) != set(cases) or first != digest(PIN)
            or any(batches["predicate"][s]["decisions"][BASE] != prior_votes[s] for s in STYLES)
            or stamp != identity(cases)):
        raise ValueError("Changed coding evidence")
    result = dict(baseline=BASE, candidate=KEY, first=first, verdicts=sha)
    for name, rows in cases.items():
        result[name] = summarize(rows, outputs[name], batches[name])
    if grade:
        save(REPORT, result)
    if result != json.loads(REPORT.read_text()):
        raise ValueError("Different Python development recount")
    for name in cases:
        for style, row in result[name]["scores"].items():
            print(name, style, row["total"], row["counts"], "gains", row["gains"], "losses", row["losses"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--collect", action="store_true")
    action.add_argument("--grade", action="store_true")
    args = parser.parse_args()
    if args.collect:
        read(True)
        print("Sealed coding development", digest(PIN))
    else:
        assess(args.grade)
