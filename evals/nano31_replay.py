"""Matched Nano 3.1 replay. Only --collect runs models and only --grade runs submissions."""
import argparse
import json
import math
from pathlib import Path

from evals import nano30_replay as old, nano30_replay_grades as archive
from evals import nano31_replay_worker as worker
from evals.nano30_replay import digest, prepare, prior, public, public_worker, refs, save
from model.nano.data import BASE as STORAGE
from model.nano26.prepare import files

BASE, KEY = old.KEY, worker.KEY
PIN = Path(__file__).with_suffix(".json")
REPORT = PIN.with_name("nano31_regression.json")
RUN = STORAGE / "experiment31" / "replay"
VERDICTS = RUN / "verdicts.json"
ARCHIVE_SHA = "d481b72cb5c575683c9c127883f5c85fa767c1b3c5b521441ccb36dac9d81c44"
trial = archive.trial
SETS = ("public", *trial.NEW, *trial.OLD, "transfer")


def previous():
    report = json.loads(public_worker.verified(old.REPORT, ARCHIVE_SHA))
    if archive.sources() != report["files"]:
        raise ValueError("Changed 3.0 procedure")
    return report


def identity(rows):
    from model.nano31 import runtime
    previous()
    control = json.loads(old.PIN.read_text())["identity"]
    if old.identity(rows) != control or len(rows) != 743 or len({r["id"] for r in rows}) != 743:
        raise ValueError("Different historical inputs")
    paths = [Path(__file__), Path(worker.__file__), Path(runtime.__file__), runtime.PIN,
             prepare.ROOT / "model/nano31/PLAN.md", old.REPORT, old.PIN]
    return dict(model=worker.identity(runtime), files=files(paths), packet=control["packet"], tasks=control["tasks"])


def retention():
    from model.nano31 import runtime
    groups = refs.OLD.raw_rows()
    texts = prepare.prior.encode_prose(prepare.read()["text_test"], worker.nano.Tokenizer())
    lengths = [len(t)-1 for t in texts]
    if len(lengths) != 331 or sum(lengths) != 36217:
        raise ValueError("Changed prose controls")
    planner = worker.Planner("eco")
    with worker.model_session("benchmark", planner=planner):
        import mlx.core as mx
        import mlx.nn as nn
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        net = runtime.load()
        hits = {k: old.exact_sequences(mx, net, rows, planner) for k, rows in groups.items()}
        return dict(after=hits, lengths=lengths, updated=prior.repeat.prior.loss(mx, nn, net, texts, planner))


def once(directory, name, run, pin, collect):
    path = directory / (name + ".json")
    if collect:
        if not path.exists():
            print("Collecting", KEY, name, flush=True)
            save(path, dict(identity=pin["identity"], run=run()))
        pin["runs"][name] = digest(path)
    data = json.loads(public_worker.verified(path, pin["runs"][name]))
    if data["identity"] != pin["identity"]:
        raise ValueError("Different replay inputs")
    return data["run"]


def validate(rows, arm, stamp):
    refs.previous.validate(rows, arm, KEY)
    metrics = arm["metrics"]
    if (arm["identity"] != stamp["model"] or any(
            r["route"] != "language" or type(r["generation_tokens"]) is not int
            or type(r["prompt_tokens"]) is not int for r in arm["cases"])
            or metrics["tokens_including_stops"] != sum(r["generation_tokens"] for r in arm["cases"])
            or not all(math.isfinite(metrics[k]) and metrics[k] > 0
                       for k in ("generation_seconds", "peak_mlx_bytes"))):
        raise ValueError("Unmatched raw generation evidence")


def read(collect=False):
    if collect:
        if PIN.exists():
            raise FileExistsError(PIN)
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    tasks, original = prior.repeat.original.packets()
    transfer = prior.transfer.cases()
    rows = original + transfer
    stamp = identity(rows)
    pin = dict(identity=stamp, runs={}) if collect else json.loads(PIN.read_text())
    if pin["identity"] != stamp:
        raise ValueError("Changed replay packet")
    arm = once(RUN, "generation", lambda: refs.previous.runner.invoke(worker, rows, KEY), pin, collect)
    validate(rows, arm, stamp)
    groups = {KEY: {}}
    refs.OLD.partition(groups, dict(tasks, transfer=transfer), {KEY: arm}, [KEY])
    raw = once(RUN, "retention", retention, pin, collect)
    if identity(rows) != stamp or set(pin["runs"]) != {"generation", "retention"}:
        raise ValueError("Changed inputs during replay")
    if collect:
        save(PIN, pin)
    return groups[KEY], raw, arm["metrics"]


def public_controls(tasks, arms, control, published):
    """Rebuild the exact 2.9/3.0 matrix to identify reusable, verified isolated verdicts."""
    first = json.loads(public_worker.verified(prior.REPORT, prior.FIRST_SHA))
    original = archive.historical_votes(tasks, arms, first)
    earlier, _ = prior.repeat.read()
    grouped = {prior.KEY: {}}
    refs.OLD.partition(grouped, tasks, {prior.KEY: earlier}, [prior.KEY])
    matrix = dict(arms)
    matrix[trial.BASE] = grouped[prior.KEY]
    matrix[trial.KEY] = {k: control[k] for k in tasks}
    items = trial.submissions(tasks, matrix)
    votes, evidence = archive.decisions(items, original, published["files"], False, published)
    if any(published[k] != value for k, value in evidence.items()):
        raise ValueError("Changed 3.0 verdict counts")
    return items, votes


def decisions(path, items, controls, stamp, grade, expected):
    matched, pending = prior.reuse(items, *controls)
    identity = dict(files=stamp, submissions=public.digest(items), pending=public.digest(pending))
    if grade and not path.exists():
        print("Reusing", len(matched), "isolated verdicts. Grading", len(pending), flush=True)
        save(path, dict(identity=identity, **trial.execution.verdicts(pending)))
    sha = digest(path) if grade else expected["verdicts"]
    cache = json.loads(public_worker.verified(path, sha))
    if (cache["identity"] != identity or set(cache["answers"]) != set(pending)
            or any(type(v) is not bool for v in cache["answers"].values())
            or cache["distinct"] != len({public.digest(v) for v in pending.values()})):
        raise ValueError("Different sandbox evidence")
    return {**matched, **cache["answers"]}, dict(
        verdicts=sha, reused=len(matched), graded=len(pending), distinct=cache["distinct"])


def transfer(control, current):
    rows, arms = prior.transfer.read()
    for responses in (control, current):
        archive.shared.matches(arms[prior.KEY], responses)
    arms.pop(prior.KEY)
    arms[trial.BASE], arms[trial.KEY] = control, current
    return trial.compare(rows, {k: trial.literal(rows, v) for k, v in arms.items()}, paired=True)


def names(item):
    # Translate the two fixed scoring slots only after all submission keys have been consumed.
    slots = {trial.BASE: BASE, trial.KEY: KEY}
    if isinstance(item, dict):
        return {slots.get(k, k): names(v) for k, v in item.items()}
    return item


def verify_prior(result, published):
    history, control = result["retention"], published["retention"]
    if (history["before"] != control["after"] or history["prose"]["before"] != control["prose"]["after"]
            or {k: g["before"] for k, g in history["groups"].items()} !=
               {k: g["after"] for k, g in control["groups"].items()}):
        raise ValueError("Different baseline retention")

    def verify(row, baseline):
        if row["total"] != baseline["total"]:
            raise ValueError("Changed sample size")
        for field in ("counts", "complete"):
            before = {k: v for k, v in baseline.get(field, {}).items() if k != archive.BASE}
            after = {k: v for k, v in row.get(field, {}).items() if k != KEY}
            if before != after or (field in baseline and KEY not in row.get(field, {})):
                raise ValueError("Different baseline scores")
        if "tasks" in baseline:
            for task, part in baseline["tasks"].items():
                verify(row["tasks"][task], part)
            verify(row["mixed"], baseline["mixed"])

    for name in SETS:
        verify(result["scores"][name], published["scores"][name])
    for name in public.SUITES:
        verify(result["scores"]["categories"][name], published["scores"]["categories"][name])


def legacy(published, tasks, answers, raw):
    """Track 2.9 successes that 3.0 already lost, apart from new regressions."""
    scores = published["scores"]
    if scores["public"]["raw"]["losses"]:
        raise ValueError("Expected no earlier public losses")
    lost = {(name, i) for name in SETS for i in scores[name]["raw"]["lost_ids"]}
    hits = {(name, r["id"]) for name in SETS[1:]
            for r in trial.literal(tasks[name], answers[name]) if r["passed"]}
    earlier = {(k, i) for k, group in published["retention"]["groups"].items() for i in group["lost_ids"]}
    now = {(k, i) for k, group in raw["after"].items() for i in group}

    def recovery(missing, correct):
        return dict(previous_losses=len(missing), recovered=len(missing & correct), missing=len(missing - correct))

    return dict(generated=recovery(lost, hits), sequences=recovery(earlier, now))


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if grade else json.loads(REPORT.read_text())
    published = previous()
    paths = [PIN, old.PIN, old.REPORT, Path(__file__)]
    stamp = files(paths)
    answers, raw, metrics = read()
    control, before, _ = old.read()
    tasks, arms, _ = prior.repeat.original.read()
    controls = public_controls(tasks, arms, control, published)
    arms[trial.BASE] = {k: control[k] for k in tasks}
    arms[trial.KEY] = {k: answers[k] for k in tasks}
    history = prior.combine(dict(before=before["after"], lengths=before["lengths"],
                                 original=before["updated"]), raw)
    items = trial.submissions(tasks, arms)
    votes, evidence = decisions(VERDICTS, items, controls, stamp, grade, expected)
    result = trial.score(tasks, arms, history, votes)
    result["scores"]["transfer"] = transfer(control["transfer"], answers["transfer"])
    result["checks"]["no_lost_successes"] &= not result["scores"]["transfer"]["raw"]["losses"]
    result["scores"] = names(result["scores"])
    verify_prior(result, published)
    recovery = legacy(published, dict(tasks, transfer=prior.transfer.cases()), answers, raw)
    if (published != previous() or stamp != files(paths)
            or digest(VERDICTS) != evidence["verdicts"]):
        raise ValueError("Changed replay evidence")
    record = dict(files=stamp, metrics=metrics, **evidence, **result, legacy=recovery)
    if grade:
        save(REPORT, record)
    if json.loads(REPORT.read_text()) != record:
        raise ValueError("Replay recount failed")
    print("Set total", BASE, KEY, "gains losses")
    for name in SETS:
        row = result["scores"][name]
        print(name, row["total"], row["counts"][BASE], row["counts"][KEY],
              row["raw"]["gains"], row["raw"]["losses"])
    h = result["retention"]
    print("Teacher-forced", h["total"], h["before"], h["after"], h["gains"], h["losses"])
    print("Prose", h["prose"], "worker", metrics, "legacy", recovery)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--collect", action="store_true", help="collect first responses on MLX")
    actions.add_argument("--grade", action="store_true", help="grade new submissions in isolation")
    args = parser.parse_args()
    if args.collect:
        read(True)
        print("Sealed", digest(PIN))
    else:
        assess(args.grade)
