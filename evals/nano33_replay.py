"""Replay historical controls against Nano 3.2r. No flag means a read-only CPU recount."""
import argparse
import json
from pathlib import Path

from evals import nano32_confirm_replay as archive, nano33_replay_worker as worker
from evals.nano32_confirm_replay import SETS, baseline, digest, files, prior, refs, save, shared
from model.nano.data import BASE as STORAGE

BASE, KEY = archive.KEY, worker.KEY
PIN = Path(__file__).with_suffix(".json")
REPORT = PIN.with_name("nano33_regression.json")
RUN = STORAGE / "experiment33" / "replay"
VERDICTS = RUN / "verdicts.json"
ARCHIVE_SHA = "a130bfb3e4869f5d4daed3d5104b234605f7b8d7cf18ad6dfa3130d20e79152d"
MISSED_LOGIC = (1453, 1505)


def previous():
    report = json.loads(shared.public_worker.verified(archive.REPORT, ARCHIVE_SHA))
    pin = json.loads(shared.public_worker.verified(
        archive.PIN, report["files"][str(archive.PIN.relative_to(shared.prepare.ROOT))]))
    for record in (report, pin["identity"]):
        if record["candidate"] != BASE or record["score_key"] != shared.KEY:
            raise ValueError("Unexpected 3.2r scorer mapping")
        for name, value in record["files"].items():
            if digest(shared.prepare.ROOT / name) != value:
                raise ValueError("Changed 3.2r dependency " + name)
    return report


def identity(rows):
    from model.nano33 import prepare, runtime
    previous()
    control = json.loads(archive.PIN.read_text())["identity"]
    if archive.identity(rows) != control:
        raise ValueError("Different 3.2r replay packet")
    paths = [Path(__file__), Path(worker.__file__), Path(runtime.__file__), runtime.PIN,
             prepare.PLAN, prepare.PIN, archive.PIN, archive.REPORT, Path(shared.__file__)]
    return dict(candidate=KEY, baseline=BASE, model=worker.identity(runtime), files=files(paths),
                packet=control["packet"], tasks=control["tasks"])


def retention():
    from model.nano33 import runtime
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
    # Refuse invalid indices, duplicates and nonfinite loss values before sealing.
    shared.trial.retention_summary(dict(raw, before=raw["after"], original=raw["updated"]),
                                   {"familiar": 1792, "earlier": 384})
    if collect:
        save(PIN, pin)
    return groups[KEY], raw, arm["metrics"]


def public_controls(tasks, arms, control, published):
    """Reconstruct 3.2r specifically. The initial 3.2 trial has a different verdict file."""
    older, _, _ = baseline.read()
    controls = shared.public_controls(tasks, arms, older, shared.previous())
    items = shared.trial.submissions(tasks, shared.matrix(tasks, arms, older, control))
    votes, evidence = shared.decisions(archive.VERDICTS, items, controls, published["files"], False, published)
    if any(published[k] != value for k, value in evidence.items()):
        raise ValueError("Changed 3.2r verdict counts")
    return items, votes


def verify_prior(result, published):
    # 3.2r retained a legacy column name. Translate only the archived score columns.
    def label(item):
        if not isinstance(item, dict):
            return item
        return {BASE if k == published["score_key"] else k: label(v) for k, v in item.items()}

    shared.verify_prior(result, dict(published, scores=label(published["scores"])),
                        earlier=archive.BASE, candidate=KEY)


def recovery(published, tasks, answers, raw):
    """Revisiting two missed sequences is distinct from retaining existing successes."""
    prior_losses = published["retention"]["groups"]["familiar"]["lost_ids"]
    if prior_losses != list(MISSED_LOGIC):
        raise ValueError("Unexpected 3.2r logic controls")
    legacy = shared.legacy(published, tasks, answers, raw)
    correct = set(raw["after"]["familiar"])
    legacy["logic"] = dict(lost_ids=prior_losses, recovered_ids=sorted(set(prior_losses) & correct),
                           missing_ids=sorted(set(prior_losses) - correct))
    return legacy


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if grade else json.loads(REPORT.read_text())
    published = previous()
    paths = [PIN, archive.PIN, archive.REPORT, Path(__file__), Path(shared.__file__)]
    stamp = files(paths)
    answers, raw, metrics = read()
    control, before, _ = archive.read()
    tasks, arms, _ = prior.repeat.original.read()
    controls = public_controls(tasks, arms, control, published)
    result, evidence = shared.compare(tasks, arms, control, before, answers, raw, controls,
                                      stamp, grade, expected, left=BASE, right=KEY, verdicts=VERDICTS)
    verify_prior(result, published)
    legacy = recovery(published, dict(tasks, transfer=prior.transfer.cases()), answers, raw)
    if published != previous() or stamp != files(paths) or digest(VERDICTS) != evidence["verdicts"]:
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
    print("Prose", h["prose"], "worker", metrics, "3.2r logic revisited", legacy["logic"])
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--collect", action="store_true", help="collect raw answers and retention once")
    action.add_argument("--grade", action="store_true", help="grade changed submissions in isolation")
    args = parser.parse_args()
    if args.collect:
        read(True)
        print("Sealed", digest(PIN))
    else:
        assess(args.grade)
