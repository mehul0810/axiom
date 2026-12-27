"""Recount Nano 3.0 with the exact 2.9 comparison matrix and isolated graders."""
import json
from pathlib import Path

from evals import nano30_replay as replay, reading_grades as shared
from evals.nano30_replay import KEY, PIN, REPORT, digest, prepare, prior, public, public_worker, refs, save

VERDICTS = replay.RUN / "verdicts.json"
trial = prior.trial
BASE = shared.replay.study.KEY


def grade_paths():
    published = json.loads(public_worker.verified(prior.REPORT, prior.FIRST_SHA))
    sha = published["identity"]["files"]["evals/nano29_results.json"]
    first = json.loads(public_worker.verified(trial.REPORT, sha))
    for name, expected in first["files"].items():
        path = prepare.ROOT / "src/axiom/tools/checks.py" if name == "checks.py" else refs.HERE / name
        if digest(path) != expected:
            raise ValueError("Changed historical grader " + name)
        yield path


def sources():
    paths = [Path(__file__), PIN, Path(replay.__file__), Path(shared.__file__), Path(prior.__file__),
             prior.REPORT, prior.CHECK, prior.repeat.PIN, prior.transfer.PINS, trial.REPORT,
             prior.repeat.original.PINS]
    paths.extend(grade_paths())
    return prepare.prior.prior.old.files(paths)


def historical_votes(tasks, arms, published):
    """Bind earlier isolated decisions to the original grader, case, tests and answer."""
    pins = published["identity"]["files"]
    first = json.loads(public_worker.verified(trial.REPORT, pins["evals/nano29_results.json"]))
    if (digest(prior.repeat.PIN) != pins["evals/nano29_repeat.json"]
            or digest(prior.repeat.original.PINS) != first["first"]):
        raise ValueError("Changed reference arms")
    items = trial.submissions(tasks, arms)
    votes = json.loads(public_worker.verified(trial.VERDICTS, first["verdicts"]))
    identity = dict(first=first["first"], files=first["files"], submissions=public.digest(items))
    if votes["identity"] != identity:
        raise ValueError("Historical verdicts do not match")
    return items, votes["answers"]


def decisions(items, original, stamp, grade, expected):
    matched, pending = prior.reuse(items, *original)
    identity = dict(files=stamp, submissions=public.digest(items), pending=public.digest(pending))
    if grade and not VERDICTS.exists():
        print("Reusing", len(matched), "isolated verdicts. Grading", len(pending), flush=True)
        save(VERDICTS, dict(identity=identity, **trial.execution.verdicts(pending)))
    sha = digest(VERDICTS) if grade else expected["verdicts"]
    cache = json.loads(public_worker.verified(VERDICTS, sha))
    if (cache["identity"] != identity or set(cache["answers"]) != set(pending)
            or cache["distinct"] != len({public.digest(v) for v in pending.values()})):
        raise ValueError("Different sandbox evidence")
    return {**matched, **cache["answers"]}, dict(
        verdicts=sha, reused=len(matched), graded=len(pending), distinct=cache["distinct"])


def transfer(answers):
    cases, arms = prior.transfer.read()
    shared.matches(arms[prior.KEY], answers)
    if any(r["route"] != "language" for r in arms[prior.KEY]):
        raise ValueError("Expected standalone transfer reference")
    arms[trial.BASE], arms[trial.KEY] = arms.pop(prior.KEY), answers
    return trial.compare(cases, {k: trial.literal(cases, v) for k, v in arms.items()}, paired=True)


def verify_prior(result, published):
    h, old = result["retention"], published["retention"]
    if (h["before"] != old["after"] or h["prose"]["before"] != old["prose"]["after"]
            or any(v["before"] != old["groups"][k]["after"] for k, v in h["groups"].items())):
        raise ValueError("Changed previous retention")
    groups = result["scores"]
    reference = dict(published["scores"], transfer=json.loads(prior.CHECK.read_text())["scores"])
    for rows, controls in ((groups, reference), (groups["categories"], reference["categories"])):
        for name, row in rows.items():
            if name == "categories":
                continue
            for field in ("counts", "complete"):
                for key, n in row.get(field, {}).items():
                    if key != trial.KEY and controls[name][field][prior.KEY if key == trial.BASE else key] != n:
                        raise ValueError("Changed reference score for " + name)


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if grade else json.loads(REPORT.read_text())
    stamp = sources()
    answers, raw, metrics = replay.read()
    published = json.loads(public_worker.verified(prior.REPORT, prior.FIRST_SHA))
    tasks, arms, _ = prior.repeat.original.read()
    original = historical_votes(tasks, arms, published)
    previous, before = prior.repeat.read()
    previous_parts = {prior.KEY: {}}
    refs.OLD.partition(previous_parts, tasks, {prior.KEY: previous}, [prior.KEY])
    # Use the fixed left and right slots of the archived scorer. Rename them
    # back to the measured versions before writing the aggregate report.
    arms[trial.BASE] = previous_parts[prior.KEY]
    arms[trial.KEY] = {k: answers[k] for k in tasks}
    history = prior.combine(dict(before=before["after"], lengths=before["lengths"],
                                 original=before["updated"]), raw)
    items = trial.submissions(tasks, arms)
    votes, evidence = decisions(items, original, stamp, grade, expected)
    result = trial.score(tasks, arms, history, votes)
    result["scores"]["transfer"] = transfer(answers["transfer"])
    result["checks"]["no_lost_successes"] &= not result["scores"]["transfer"]["raw"]["losses"]
    verify_prior(result, published)
    result["scores"] = shared.names(result["scores"], KEY)
    if stamp != sources() or digest(VERDICTS) != evidence["verdicts"]:
        raise ValueError("Changed evidence during scoring")
    record = dict(files=stamp, metrics=metrics, **evidence, **result)
    if grade:
        save(REPORT, record)
    if json.loads(REPORT.read_text()) != record:
        raise ValueError("Replay recount failed")
    print("Set / total", BASE, KEY, "gains losses")
    for name in ("public", *trial.NEW, *trial.OLD, "transfer"):
        row = result["scores"][name]
        print(name, row["total"], row["counts"][BASE], row["counts"][KEY],
              row["raw"]["gains"], row["raw"]["losses"])
    h = result["retention"]
    print("Teacher-forced", h["total"], h["before"], h["after"], h["gains"], h["losses"])
    print("Prose", h["prose"], "worker", metrics)
    return record
