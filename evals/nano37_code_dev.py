"""Compare three paired Python panels. Only --grade executes submitted programs."""
import argparse
import json
from pathlib import Path
import re

from evals import nano36_code_dev as old, nano37_controls as controls
from evals.nano36_code_dev import STYLES, digest, files, grader, normal, public, public_worker, save
from evals.nano37_controls import BASE, KEY
from model.nano.data import ROOT
from model.nano37 import coding

MODELS = BASE, KEY
ARCHIVE = "predicate", "composition"
PANELS = (*ARCHIVE, "conditional")
PRIOR = "3e62a22cb0df2aeb6bddaed28d8b82654f6256a29733f1608da433a0a10a06ed"
REPORT = Path(__file__).with_suffix(".json")
PIN = REPORT.with_name("nano37_code_dev_first.json")
VERDICTS = controls.RUN/"coding-dev-verdicts.json"


def packet():
    cases = dict(old.packet(), conditional=coding.development_cases())
    rows = [r for group in cases.values() for r in group]
    if (tuple(cases) != PANELS or any(len(group) != 48 for group in cases.values())
            or any(r["suite"] != "code" for r in rows)
            or len({normal(r["prompt"]) for r in rows}) != 144 or len({r["id"] for r in rows}) != 144
            or len({r["expected"] for r in rows}) != 72 or len({r["tests"] for r in rows}) != 72):
        raise ValueError("Overlapping or incomplete Python panels")
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if ((a["style"], b["style"]) != STYLES or a["expected"] != b["expected"]
                or a["tests"] != b["tests"]):
            raise ValueError("Different paired tasks")
    return cases


def required(sha):
    # arm() may generate when given None. Validate the whole manifest before any replay.
    if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha):
        raise ValueError("Missing first-response digest")
    return sha


def previous(cases):
    """Authenticate original 3.6 models, tasks and grading code without loading any weights."""
    report = json.loads(public_worker.verified(old.REPORT, PRIOR))
    first = json.loads(public_worker.verified(old.PIN, report["first"]))
    stamp = first["identity"]
    if (report["candidate"] != BASE or report["baseline"] != old.BASE
            or set(stamp["models"]) != set(old.MODELS) or set(first["runs"]) != set(old.MODELS)
            or stamp["cases"] != public.digest({k: cases[k] for k in ARCHIVE})
            or (stamp["cap"], stamp["context"], stamp["decoding"]) != (grader.CAP, grader.CONTEXT, "greedy")
            or any(digest(ROOT/path) != sha for path, sha in stamp["files"].items())):
        raise ValueError("Changed 3.6 coding development inputs")
    required(first["runs"][BASE])
    return report, first


def identity(cases):
    from model.nano31 import runtime as trunk
    from model.nano37 import runtime
    _, first = previous(cases)
    base = first["identity"]["models"][BASE]
    current = runtime.verify()
    if current["baseline"] != base["weights"] or current["parent"] != trunk.verify()["weights"]:
        raise ValueError("Different comparison baseline or language trunk")
    models = {BASE: base, KEY: {k: current[k] for k in ("weights", "parent")}}
    modules = (old, old.controls, old.controls.worker, old.old, old.old.checks, controls,
               controls.worker, controls.worker.worker, grader, coding, runtime, trunk)
    paths = [Path(__file__), old.PIN, old.REPORT, runtime.PIN, trunk.PIN, *(Path(m.__file__) for m in modules)]
    return dict(files=files(paths), models=models, cases=public.digest(cases), cap=grader.CAP,
                context=grader.CONTEXT, decoding="greedy")


def responses(module, cases, names, key, model, sha):
    prompts = [dict(prompt=r["prompt"]) for name in names for r in cases[name]]
    seal, rows = module.arm("coding-dev-"+key, key, prompts, model, sha, grader.CAP)
    required(seal)
    nano = controls.worker.nano
    tok = nano.Tokenizer()
    if ((sha is not None and seal != sha) or len(rows) != len(prompts) or
            any(r["prompt_tokens"] != len(nano.prompt_ids(tok, q["prompt"], grader.CAP))
                for q, r in zip(prompts, rows, strict=True))):
        raise ValueError("Changed Python responses or tokenization")
    return seal, {name: rows[48*i:48*(i+1)] for i, name in enumerate(names)}


def archived(cases, model):
    report, first = previous(cases)
    _, answers = responses(old.controls, cases, ARCHIVE, BASE, model, required(first["runs"][BASE]))
    evidence = json.loads(public_worker.verified(old.VERDICTS, report["verdicts"]))
    batches = evidence["batches"]
    if (evidence["first"] != report["first"] or set(batches) != set(ARCHIVE)
            or any(set(styles) != set(STYLES) for styles in batches.values())
            or any(row["positive_controls"] != 24 or set(row["decisions"]) != set(old.MODELS)
                   for styles in batches.values() for row in styles.values())):
        raise ValueError("Unmatched 3.6 verdicts")
    return answers, {k: {s: batches[k][s]["decisions"][BASE] for s in STYLES} for k in ARCHIVE}


def read(collect=False):
    if collect and PIN.exists():
        raise FileExistsError(PIN)
    cases = packet()
    stamp = identity(cases)
    hashes = dict.fromkeys(MODELS)
    if not collect:
        first = json.loads(PIN.read_text())
        if first["identity"] != stamp or set(first["runs"]) != set(MODELS):
            raise ValueError("Changed coding development inputs")
        hashes = {k: required(first["runs"][k]) for k in MODELS}
    parent, prior_votes = archived(cases, stamp["models"][BASE])
    outputs = {name: {BASE: rows} for name, rows in parent.items()}
    outputs["conditional"] = {}
    runs = {}
    for key in MODELS:
        names = ("conditional",) if key == BASE else PANELS
        runs[key], rows = responses(controls, cases, names, key, stamp["models"][key], hashes[key])
        for name, group in rows.items():
            outputs[name][key] = group
    seal = dict(identity=stamp, runs=runs)
    if stamp != identity(cases):
        raise ValueError("Changed models or grading inputs")
    if collect:
        save(PIN, seal)
    if seal != json.loads(PIN.read_text()):
        raise ValueError("Changed first responses")
    return cases, outputs, prior_votes, stamp


def summarize(rows, outputs, batches):
    """Reuse the exact paired scorer, translating its two fixed model columns."""
    if set(outputs) != set(MODELS) or any(set(v["decisions"]) != set(MODELS) for v in batches.values()):
        raise ValueError("Missing model columns")

    def translate(values, source, target):
        return {b: values[a] for a, b in zip(source, target, strict=True)}

    votes = {k: dict(v, decisions=translate(v["decisions"], MODELS, old.MODELS)) for k, v in batches.items()}
    result = old.summarize(rows, translate(outputs, MODELS, old.MODELS), votes)
    result["code_status"] = translate(result["code_status"], old.MODELS, MODELS)
    for score in result["scores"].values():
        score["counts"] = translate(score["counts"], old.MODELS, MODELS)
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
        batches = {name: {} for name in PANELS}
        for name, rows in cases.items():
            for i, style in enumerate(STYLES):
                print("Grading", name, style, flush=True)
                models = (KEY,) if name in ARCHIVE else MODELS
                votes = grader.grade_code(rows[i::2], {k: outputs[name][k][i::2] for k in models})
                if name in ARCHIVE:
                    votes["decisions"][BASE] = prior_votes[name][style]
                batches[name][style] = votes
        save(VERDICTS, dict(first=first, batches=batches))
    sha = digest(VERDICTS) if grade else expected["verdicts"]
    evidence = json.loads(public_worker.verified(VERDICTS, sha))
    batches = evidence["batches"]
    if (evidence["first"] != first or set(batches) != set(cases) or first != digest(PIN)
            or any(batches[k][s]["decisions"][BASE] != prior_votes[k][s] for k in ARCHIVE for s in STYLES)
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
