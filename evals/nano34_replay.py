"""Reconcile the historical controls with Nano 3.3. No flag runs a CPU-only recount."""
import argparse
import json
from pathlib import Path

from evals import nano33_replay as archive, nano34_replay_worker as worker
from evals.nano33_replay import SETS, STORAGE, baseline, digest, files, prior, refs, save, shared

BASE, KEY = archive.KEY, worker.KEY
PIN = Path(__file__).with_suffix(".json")
REPORT = PIN.with_name("nano34_regression.json")
RUN = STORAGE / "experiment34" / "replay"
VERDICTS = RUN / "verdicts.json"
ARCHIVE_SHA = "bc11014e2bbee7261a2eeeced5c912ec0270fb1f80d7c2475bd02a1348608ac0"


def previous():
    report = json.loads(shared.public_worker.verified(archive.REPORT, ARCHIVE_SHA))
    root = shared.prepare.ROOT
    pin = json.loads(shared.public_worker.verified(archive.PIN, report["files"][str(archive.PIN.relative_to(root))]))
    for record in (report, pin["identity"]):
        if record["candidate"] != BASE or record["baseline"] != archive.BASE:
            raise ValueError("Unexpected Nano 3.3 replay")
        for name, value in record["files"].items():
            if digest(root / name) != value:
                raise ValueError("Changed Nano 3.3 dependency " + name)
    return report


def identity(rows):
    from model.nano34 import prepare, runtime
    previous()
    control = json.loads(archive.PIN.read_text())["identity"]
    if archive.identity(rows) != control:
        raise ValueError("Changed Nano 3.3 replay packet")
    paths = [Path(__file__), Path(worker.__file__), Path(runtime.__file__), runtime.PIN,
             prepare.PLAN, prepare.PIN, archive.PIN, archive.REPORT, Path(shared.__file__)]
    return dict(candidate=KEY, baseline=BASE, model=worker.identity(runtime), files=files(paths),
                packet=control["packet"], tasks=control["tasks"])


def retention():
    from model.nano34 import runtime
    return shared.retention(runtime)


def read(collect=False):
    if collect:
        if PIN.exists():
            raise FileExistsError(PIN)
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    tasks, original = prior.repeat.original.packets()
    further = prior.transfer.cases()
    rows = original + further
    if len(rows) != 743 or len({r["id"] for r in rows}) != 743:
        raise ValueError("Incomplete historical replay")
    stamp = identity(rows)
    pin = dict(identity=stamp, runs={}) if collect else json.loads(PIN.read_text())
    if pin["identity"] != stamp:
        raise ValueError("Different replay identity")

    def once(name, generate):
        path = RUN / (name + ".json")
        if collect and not path.exists():
            print("Collecting", KEY, name, flush=True)
            save(path, dict(identity=stamp, run=generate()))
        return baseline.once(RUN, name, generate, pin, collect)

    arm = once("generation", lambda: refs.previous.runner.invoke(worker, rows, KEY))
    shared.validate(rows, arm, stamp, key=KEY)
    groups = {KEY: {}}
    refs.OLD.partition(groups, dict(tasks, transfer=further), {KEY: arm}, [KEY])
    raw = once("retention", retention)
    if (identity(rows) != stamp or set(pin["runs"]) != {"generation", "retention"}
            or len(raw["lengths"]) != 331 or sum(raw["lengths"]) != 36217):
        raise ValueError("Changed replay inputs or prose controls")
    shared.trial.retention_summary(dict(raw, before=raw["after"], original=raw["updated"]),
                                   {"familiar": 1792, "earlier": 384})
    if collect:
        save(PIN, pin)
    return groups[KEY], raw, arm["metrics"]


def recovery(published, tasks, answers, raw):
    """Previous losses are distinct from individual regressions against 3.3."""
    record = shared.legacy(published, tasks, answers, raw)
    missed = published["legacy"]["logic"]["missing_ids"]
    correct = set(raw["after"]["familiar"])
    record["logic"] = dict(lost_ids=missed, recovered_ids=sorted(set(missed) & correct),
                           missing_ids=sorted(set(missed) - correct))
    return record


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if grade else json.loads(REPORT.read_text())
    published = previous()
    stamp = files([PIN, archive.PIN, archive.REPORT, Path(__file__), Path(shared.__file__)])
    answers, raw, metrics = read()
    control, before, _ = archive.read()
    tasks, arms, _ = prior.repeat.original.read()
    controls = shared.public_controls(tasks, arms, control, published, step=archive, prior_step=archive.archive)
    result, evidence = shared.compare(tasks, arms, control, before, answers, raw, controls,
                                      stamp, grade, expected, left=BASE, right=KEY, verdicts=VERDICTS)
    shared.verify_prior(result, published, earlier=archive.BASE, candidate=KEY)
    legacy = recovery(published, dict(tasks, transfer=prior.transfer.cases()), answers, raw)
    if (published != previous() or digest(VERDICTS) != evidence["verdicts"]
            or any(digest(shared.prepare.ROOT / k) != v for k, v in stamp.items())):
        raise ValueError("Changed replay evidence")
    record = dict(candidate=KEY, baseline=BASE, files=stamp, metrics=metrics, **evidence, **result, legacy=legacy)
    if grade:
        save(REPORT, record)
    if json.loads(REPORT.read_text()) != record:
        raise ValueError("Different replay recount")
    print("Set total", BASE, KEY, "gains losses")
    for name in SETS:
        row = result["scores"][name]
        print(name, row["total"], row["counts"][BASE], row["counts"][KEY],
              row["raw"]["gains"], row["raw"]["losses"])
    h = result["retention"]
    print("Teacher-forced", h["total"], h["before"], h["after"], h["gains"], h["losses"])
    print("Prose", h["prose"], "worker", metrics, "legacy", legacy)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--collect", action="store_true", help="collect raw answers and retention once")
    action.add_argument("--grade", action="store_true", help="grade changed submissions in isolation")
    args = parser.parse_args()
    if args.collect:
        read(True)
        print("Sealed", KEY, digest(PIN))
    else:
        assess(args.grade)
