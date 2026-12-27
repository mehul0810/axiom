"""Compare historical first answers with Nano 3.1. Omit flags for an offline recount."""
import argparse
import json
import math
from pathlib import Path

from evals import nano31_replay as baseline, nano32_replay_worker as worker
from evals.nano31_replay import (SETS, decisions, digest, files, legacy, prepare, prior,
                                 public, public_worker, refs, save, transfer, trial)
from model.nano.data import BASE as STORAGE

BASE, KEY = baseline.KEY, worker.KEY
PIN = Path(__file__).with_suffix(".json")
REPORT = PIN.with_name("nano32_regression.json")
RUN = STORAGE / "experiment32" / "replay"
VERDICTS = RUN / "verdicts.json"
ARCHIVE_SHA = "bf7ad5becd85728ddb8b054eca40c0763ad359cd7d347bfbcfe0e2372ef10cae"


def previous():
    published = json.loads(public_worker.verified(baseline.REPORT, ARCHIVE_SHA))
    for record in (published, json.loads(baseline.PIN.read_text())["identity"]):
        for name, value in record["files"].items():
            if digest(prepare.ROOT / name) != value:
                raise ValueError("Changed 3.1 dependency " + name)
    baseline.previous()
    return published


def identity(rows):
    from model.nano32 import runtime
    previous()
    control = json.loads(baseline.PIN.read_text())["identity"]
    if baseline.identity(rows) != control:
        raise ValueError("Changed replay inputs")
    paths = [Path(__file__), Path(worker.__file__), Path(runtime.__file__), runtime.PIN,
             prepare.ROOT / "model/nano32/PLAN.md", baseline.REPORT, baseline.PIN]
    return dict(model=worker.identity(runtime), files=files(paths), packet=control["packet"], tasks=control["tasks"])


def retention(runtime):
    """Use the complete causal decoder for both prose likelihoods and exact sequence checks."""
    groups = refs.OLD.raw_rows()
    texts = prepare.prior.encode_prose(prepare.read()["text_test"], baseline.worker.nano.Tokenizer())
    lengths = [len(row) - 1 for row in texts]
    if len(lengths) != 331 or sum(lengths) != 36217:
        raise ValueError("Changed prose controls")
    planner = baseline.worker.Planner("eco")
    with baseline.worker.model_session("benchmark", planner=planner):
        import mlx.core as mx
        import mlx.nn as nn
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        net = runtime.load()
        hits = {k: baseline.old.exact_sequences(mx, net, rows, planner) for k, rows in groups.items()}
        return dict(after=hits, lengths=lengths, updated=prior.repeat.prior.loss(mx, nn, net, texts, planner))


def validate(rows, arm, stamp, key=KEY):
    refs.previous.validate(rows, arm, key)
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
    from model.nano32 import runtime
    tasks, original = prior.repeat.original.packets()
    further = prior.transfer.cases()
    rows = original + further
    stamp = identity(rows)
    pin = dict(identity=stamp, runs={}) if collect else json.loads(PIN.read_text())
    if pin["identity"] != stamp:
        raise ValueError("Changed replay packet")

    def once(name, generate):
        if collect and not (RUN / (name + ".json")).exists():
            print("Collecting", KEY, name, flush=True)
            save(RUN / (name + ".json"), dict(identity=stamp, run=generate()))
        return baseline.once(RUN, name, generate, pin, collect)

    arm = once("generation", lambda: refs.previous.runner.invoke(worker, rows, KEY))
    validate(rows, arm, stamp)
    groups = {KEY: {}}
    refs.OLD.partition(groups, dict(tasks, transfer=further), {KEY: arm}, [KEY])
    raw = once("retention", lambda: retention(runtime))
    if identity(rows) != stamp or set(pin["runs"]) != {"generation", "retention"}:
        raise ValueError("Changed inputs during replay")
    if collect:
        save(PIN, pin)
    return groups[KEY], raw, arm["metrics"]


def matrix(tasks, arms, left, right):
    """Populate the historical scorer's fixed slots without mutating the saved peers."""
    return {**arms, trial.BASE: {k: left[k] for k in tasks}, trial.KEY: {k: right[k] for k in tasks}}


def public_controls(tasks, arms, control, published, *, step=baseline, prior_step=baseline.old):
    """Reconstruct the preceding comparison before reusing any execution verdict."""
    older, _, _ = prior_step.read()
    controls = step.public_controls(tasks, arms, older, step.previous())
    items = trial.submissions(tasks, matrix(tasks, arms, older, control))
    votes, evidence = decisions(step.VERDICTS, items, controls, published["files"], False, published)
    if any(published[k] != value for k, value in evidence.items()):
        raise ValueError("Changed historical execution counts")
    return items, votes


def names(item, left=BASE, right=KEY):
    if isinstance(item, dict):
        slots = {trial.BASE: left, trial.KEY: right}
        return {slots.get(k, k): names(v, left, right) for k, v in item.items()}
    return item


def verify_prior(result, published, *, earlier=baseline.BASE, candidate=KEY):
    """Hold every non-candidate score, including peer task and pair breakdowns, fixed."""
    old, new = published["retention"], result["retention"]
    if (new["before"] != old["after"] or new["prose"]["before"] != old["prose"]["after"]
            or {k: v["before"] for k, v in new["groups"].items()} !=
               {k: v["after"] for k, v in old["groups"].items()}):
        raise ValueError("Different baseline retention")

    def verify(row, original):
        if row["total"] != original["total"]:
            raise ValueError("Changed sample size")
        for field in ("counts", "complete"):
            required = {k: v for k, v in original.get(field, {}).items() if k != earlier}
            actual = {k: v for k, v in row.get(field, {}).items() if k != candidate}
            if actual != required or (field in original and candidate not in row.get(field, {})):
                raise ValueError("Different baseline scores")
        if "tasks" in original:
            for task, part in original["tasks"].items():
                verify(row["tasks"][task], part)
            verify(row["mixed"], original["mixed"])

    for name in SETS:
        verify(result["scores"][name], published["scores"][name])
    for suite in public.SUITES:
        verify(result["scores"]["categories"][suite], published["scores"]["categories"][suite])


def compare(tasks, arms, control, before, answers, raw, controls, stamp, grade, expected,
            *, left=BASE, right=KEY, verdicts=VERDICTS):
    """Run the unchanged public, paired transfer and retention scorers for two checkpoints."""
    paired = matrix(tasks, arms, control, answers)
    history = prior.combine(dict(before=before["after"], lengths=before["lengths"],
                                 original=before["updated"]), raw)
    items = trial.submissions(tasks, paired)
    votes, evidence = decisions(verdicts, items, controls, stamp, grade, expected)
    result = trial.score(tasks, paired, history, votes)
    result["scores"]["transfer"] = transfer(control["transfer"], answers["transfer"])
    result["checks"]["no_lost_successes"] &= not result["scores"]["transfer"]["raw"]["losses"]
    result["scores"] = names(result["scores"], left, right)
    return result, evidence


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if grade else json.loads(REPORT.read_text())
    published = previous()
    paths = [PIN, baseline.PIN, baseline.REPORT, Path(__file__)]
    stamp = files(paths)
    answers, raw, metrics = read()
    control, before, _ = baseline.read()
    tasks, arms, _ = prior.repeat.original.read()
    controls = public_controls(tasks, arms, control, published)
    result, evidence = compare(tasks, arms, control, before, answers, raw, controls, stamp, grade, expected)
    verify_prior(result, published)
    recovery = legacy(published, dict(tasks, transfer=prior.transfer.cases()), answers, raw)
    if published != previous() or stamp != files(paths) or digest(VERDICTS) != evidence["verdicts"]:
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
    actions.add_argument("--grade", action="store_true", help="grade changed submissions in isolation")
    args = parser.parse_args()
    if args.collect:
        read(True)
        print("Sealed", digest(PIN))
    else:
        assess(args.grade)
