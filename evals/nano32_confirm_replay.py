"""Replay the full historical comparison for 3.2r using the sealed Nano 3.1 baseline."""
import argparse
import json
from pathlib import Path

from evals import nano32_confirm_replay_worker as worker, nano32_replay as shared
from evals.nano32_replay import BASE, SETS, baseline, digest, files, prior, refs, save
from model.nano32 import prepare

KEY = worker.KEY
PIN = Path(__file__).with_suffix(".json")
REPORT = PIN.with_name("nano32_confirm_regression.json")
RUN = prepare.RUN / "confirm_replay"
VERDICTS = RUN / "verdicts.json"


def identity(rows):
    from model.nano32 import conservative
    shared.previous()
    control = json.loads(baseline.PIN.read_text())["identity"]
    if baseline.identity(rows) != control:
        raise ValueError("Changed 3.1 replay packet")
    paths = [Path(__file__), Path(worker.__file__), Path(shared.__file__),
             Path(conservative.__file__), conservative.PIN, baseline.PIN, baseline.REPORT]
    return dict(candidate=KEY, score_key=shared.KEY, model=worker.identity(conservative),
                files=files(paths), packet=control["packet"], tasks=control["tasks"])


def retention():
    from model.nano32 import conservative
    return shared.retention(conservative)


def read(collect=False):
    if collect:
        if PIN.exists():
            raise FileExistsError(PIN)
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    tasks, original = prior.repeat.original.packets()
    further = prior.transfer.cases()
    rows = original + further
    if len(rows) != 743 or len({row["id"] for row in rows}) != 743:
        raise ValueError("Incomplete historical replay")
    stamp = identity(rows)
    pin = dict(identity=stamp, runs={}) if collect else json.loads(PIN.read_text())
    if pin["identity"] != stamp:
        raise ValueError("Changed 3.2r replay identity")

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
        raise ValueError("Changed 3.2r inputs or prose controls")
    if collect:
        save(PIN, pin)
    return groups[KEY], raw, arm["metrics"]


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if grade else json.loads(REPORT.read_text())
    published = shared.previous()
    paths = [PIN, baseline.PIN, baseline.REPORT, Path(__file__), Path(shared.__file__)]
    stamp = files(paths)
    answers, raw, metrics = read()
    control, before, _ = baseline.read()
    tasks, arms, _ = prior.repeat.original.read()
    controls = shared.public_controls(tasks, arms, control, published)
    # The shared scorer uses a fixed candidate slot. Only the aggregate scores
    # use that label, while the worker, first-response seal and metadata use 3.2r.
    result, evidence = shared.compare(tasks, arms, control, before, answers, raw, controls,
                                      stamp, grade, expected, verdicts=VERDICTS)
    shared.verify_prior(result, published)
    recovery = shared.legacy(published, dict(tasks, transfer=prior.transfer.cases()), answers, raw)
    if published != shared.previous() or stamp != files(paths) or digest(VERDICTS) != evidence["verdicts"]:
        raise ValueError("Changed 3.2r replay evidence")
    record = dict(candidate=KEY, score_key=shared.KEY, files=stamp, metrics=metrics,
                  **evidence, **result, legacy=recovery)
    if grade:
        save(REPORT, record)
    if json.loads(REPORT.read_text()) != record:
        raise ValueError("3.2r replay recount failed")
    print("Set total", BASE, KEY, "gains losses")
    for name in SETS:
        row = result["scores"][name]
        print(name, row["total"], row["counts"][BASE], row["counts"][shared.KEY],
              row["raw"]["gains"], row["raw"]["losses"])
    h = result["retention"]
    print("Teacher-forced", h["total"], h["before"], h["after"], h["gains"], h["losses"])
    print("Prose", h["prose"], "worker", metrics, "3.1 losses revisited", recovery)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--collect", action="store_true", help="collect first answers and retention once")
    action.add_argument("--grade", action="store_true", help="grade changed submissions in isolation")
    args = parser.parse_args()
    if args.collect:
        read(True)
        print("Sealed", digest(PIN))
    else:
        assess(args.grade)
