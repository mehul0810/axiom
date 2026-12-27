"""Measure the three archived coding panels. Only --grade executes changed submissions."""
import argparse
import json
from pathlib import Path

from evals import nano37_code_dev as archive, nano38_controls as controls
from evals.nano37_code_dev import PANELS, STYLES, grader, packet, required
from evals.nano38_controls import BASE, KEY, digest, files, public, public_worker, save
from evals.nano38_development import candidate, sealed

MODELS = BASE, KEY
# Keep the original scorer's panel order. All three are now retention checks.
ARCHIVE = archive.ARCHIVE
RETAINED = PANELS
PRIOR = "58e928a39db9fceb8a6f15c9b553f5ddd53a4cb5ebb8c3f93ba996f77baad2b8"
REPORT = Path(__file__).with_suffix(".json")
PIN = REPORT.with_name("nano38_code_dev_first.json")
VERDICTS = controls.RUN / "coding-dev-verdicts.json"


def previous(cases):
    report, first = sealed(archive.REPORT, PRIOR, archive.PIN)
    stamp = first["identity"]
    if (report["candidate"] != BASE or report["baseline"] != archive.BASE
            or set(stamp["models"]) != set(archive.MODELS) or set(first["runs"]) != set(archive.MODELS)
            or tuple(cases) != PANELS or stamp["cases"] != public.digest(cases)
            or (stamp["cap"], stamp["context"], stamp["decoding"]) != (grader.CAP, grader.CONTEXT, "greedy")):
        raise ValueError("Changed 3.7 Python development inputs")
    required(first["runs"][BASE])
    return report, first


def identity(cases):
    from model.nano38 import runtime
    prior = previous(cases)[1]["identity"]
    base = prior["models"][BASE]
    model = candidate(runtime.verify(), base)
    modules = (archive, archive.controls, controls, controls.worker, controls.worker.worker, grader, runtime)
    paths = [Path(__file__), Path(__file__).with_name("nano38_development.py"),
             archive.PIN, archive.REPORT, runtime.PIN, *(Path(m.__file__) for m in modules)]
    return dict(prior, files=files(paths), models={BASE: base, KEY: model})


def archived(cases, model):
    report, first = previous(cases)
    data = json.loads(public_worker.verified(archive.VERDICTS, report["verdicts"]))
    batches = data["batches"]
    if (data["first"] != report["first"] or set(batches) != set(PANELS)
            or any(set(group) != set(STYLES) for group in batches.values())
            or any(v["positive_controls"] != 24 or set(v["decisions"]) != set(archive.MODELS)
                   for group in batches.values() for v in group.values())):
        raise ValueError("Unmatched 3.7 Python verdicts")
    seal, outputs = archive.responses(archive.controls, cases, PANELS, BASE, model, first["runs"][BASE])
    votes = {k: {s: batches[k][s]["decisions"][BASE] for s in STYLES} for k in PANELS}
    return seal, outputs, votes


def read(collect=False):
    if collect and PIN.exists():
        raise FileExistsError(PIN)
    cases = packet()
    stamp = identity(cases)
    first = None if collect else json.loads(PIN.read_text())
    if first is not None:
        if first["identity"] != stamp or set(first["runs"]) != set(MODELS):
            raise ValueError("Changed coding inputs")
        for k in MODELS:
            required(first["runs"][k])
    base_sha, before, votes = archived(cases, stamp["models"][BASE])
    if first is not None and first["runs"][BASE] != base_sha:
        raise ValueError("Changed baseline answers")
    sha, after = archive.responses(controls, cases, PANELS, KEY, stamp["models"][KEY],
                                   None if first is None else first["runs"][KEY])
    record = dict(identity=stamp, runs={BASE: base_sha, KEY: sha})
    if stamp != identity(cases):
        raise ValueError("Changed models or inputs")
    if collect:
        save(PIN, record)
    if json.loads(PIN.read_text()) != record:
        raise ValueError("Changed coding responses")
    return cases, {k: {BASE: before[k], KEY: after[k]} for k in PANELS}, votes, stamp


def summarize(rows, outputs, batches):
    """Recount using the original paired grader and restore the current model labels."""
    if set(outputs) != set(MODELS) or any(set(v["decisions"]) != set(MODELS) for v in batches.values()):
        raise ValueError("Missing coding columns")

    def project(values):
        return {k: values[m] for k, m in zip(archive.MODELS, MODELS, strict=True)}

    def restore(values):
        return {k: values[m] for k, m in zip(MODELS, archive.MODELS, strict=True)}

    votes = {k: dict(v, decisions=project(v["decisions"])) for k, v in batches.items()}
    result = archive.summarize(rows, project(outputs), votes)
    result["code_status"] = restore(result["code_status"])
    for row in result["scores"].values():
        row["counts"] = restore(row["counts"])
    return result


def verdicts(rows, answers, before, style, grade):
    """Separate byte-identical submissions from changed submissions to the same tests."""
    if len(rows) != 24 or {r["id"] for r in rows} != set(before):
        raise ValueError("Different development tasks")
    changed, reused = {}, {}
    for case, a, b in zip(rows, answers[BASE], answers[KEY], strict=True):
        if a["answer"] == b["answer"]:
            reused[case["id"]] = before[case["id"]]
        else:
            changed[case["id"]] = (b["answer"], case["tests"])
    if grade:
        decisions = dict(reused)
        if changed:
            if grader.grade_code(rows, {})["positive_controls"] != 24:
                raise ValueError("Incomplete reference controls")
            for idx, (answer, tests) in changed.items():
                source = grader.admissible(answer)
                decisions[idx] = ("rejected" if source is None else
                                  "passed" if grader.execute(source, tests) else "failed")
        style.update(positive_controls=24, decisions={BASE: before, KEY: decisions})
    if (style["decisions"][BASE] != before or
            any(style["decisions"][KEY][idx] != v for idx, v in reused.items())):
        raise ValueError("Changed verdict for unchanged development answer")
    return len(changed)


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if grade else json.loads(REPORT.read_text())
    first = digest(PIN)
    if expected is not None and expected["first"] != first:
        raise ValueError("Changed initial responses")
    cases, outputs, prior, stamp = read()
    baseline = previous(cases)[0]
    fresh = grade and not VERDICTS.exists()
    if fresh:
        batches = {k: {s: {} for s in STYLES} for k in PANELS}
    else:
        sha = digest(VERDICTS) if grade else expected["verdicts"]
        evidence = json.loads(public_worker.verified(VERDICTS, sha))
        batches = evidence["batches"]
        if evidence["first"] != first or set(batches) != set(cases):
            raise ValueError("Changed Python evidence")
    result = dict(baseline=BASE, candidate=KEY, first=first)
    graded = 0
    for name, rows in cases.items():
        for i, s in enumerate(STYLES):
            arms = {k: outputs[name][k][i::2] for k in MODELS}
            graded += verdicts(rows[i::2], arms, prior[name][s], batches[name][s], fresh)
        panel = summarize(rows, outputs[name], batches[name])
        if (panel["code_status"][BASE] != baseline[name]["code_status"][BASE] or
                any(v["counts"][BASE] != baseline[name]["scores"][k]["counts"][BASE]
                    for k, v in panel["scores"].items())):
            raise ValueError("Different Python baseline scores")
        result[name] = panel
    if first != digest(PIN) or stamp != identity(cases):
        raise ValueError("Changed inputs during coding comparison")
    if fresh:
        save(VERDICTS, dict(first=first, batches=batches))
        sha = digest(VERDICTS)
    if json.loads(public_worker.verified(VERDICTS, sha)) != dict(first=first, batches=batches):
        raise ValueError("Unmatched Python evidence")
    result.update(verdicts=sha, graded=graded, reused=144-graded)
    if grade:
        save(REPORT, result)
    if json.loads(REPORT.read_text()) != result:
        raise ValueError("Different Python development recount")
    for name in PANELS:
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
