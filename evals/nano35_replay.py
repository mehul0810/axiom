"""Recount sealed Nano 3.5 historical controls. Only --grade can execute submissions."""
import json
from pathlib import Path

from evals import nano34_replay as archive, nano35_worker as worker
from evals.nano34_replay import SETS, STORAGE, baseline, digest, files, prior, refs, save, shared

KEY, BASE = worker.KEY, archive.KEY
PIN = Path(__file__).with_suffix(".json")
REPORT = PIN.with_name("nano35_regression.json")
RUN = STORAGE / "experiment35" / "replay"
VERDICTS = RUN / "verdicts.json"
ARCHIVE_SHA = "b14b9280d9aa9b5a8c8db5e03450a2bf48889fb9e35846e00b46106a1956feeb"


def previous():
    report = json.loads(shared.public_worker.verified(archive.REPORT, ARCHIVE_SHA))
    root = shared.prepare.ROOT
    sha = report["files"][str(archive.PIN.relative_to(root))]
    pin = json.loads(shared.public_worker.verified(archive.PIN, sha))
    for record in (report, pin["identity"]):
        if record["candidate"] != BASE or record["baseline"] != archive.BASE:
            raise ValueError("Unexpected 3.4 replay columns")
        for name, expected in record["files"].items():
            if digest(root / name) != expected:
                raise ValueError("Changed 3.4 dependency " + name)
    return report


def identity(rows):
    previous()
    control = json.loads(archive.PIN.read_text())["identity"]
    model = worker.model()
    if archive.identity(rows) != control or model["parent"] != control["model"]["weights"]:
        raise ValueError("Changed 3.4 packet or parent")
    paths = [Path(m.__file__) for m in (archive, shared, baseline)]
    return dict(candidate=KEY, baseline=BASE, model=model, packet=control["packet"], tasks=control["tasks"],
                files=worker.sources(Path(__file__), archive.PIN, archive.REPORT, *paths))


def retention():
    from model.nano35 import runtime
    return shared.retention(runtime)


def read(collect=False):
    worker.actions.start(RUN, PIN, collect)
    tasks, original = prior.repeat.original.packets()
    transfer = prior.transfer.cases()
    rows = original + transfer
    if len(rows) != 743 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Incomplete replay inputs")
    stamp = identity(rows)
    pin = dict(identity=stamp, runs={}) if collect else json.loads(PIN.read_text())
    if pin["identity"] != stamp:
        raise ValueError("Changed replay inputs")

    def once(name, generate):
        path = RUN / (name + ".json")
        if collect and not path.exists():
            print("Collecting", KEY, name, flush=True)
            save(path, dict(identity=stamp, run=generate()))
        return baseline.once(RUN, name, generate, pin, collect)

    arm = once("generation", lambda: refs.previous.runner.invoke(worker, rows, KEY))
    shared.validate(rows, arm, stamp, key=KEY)
    groups = {KEY: {}}
    refs.OLD.partition(groups, dict(tasks, transfer=transfer), {KEY: arm}, [KEY])
    raw = once("retention", retention)
    if (identity(rows) != stamp or set(pin["runs"]) != {"generation", "retention"}
            or len(raw["lengths"]) != 331 or sum(raw["lengths"]) != 36217):
        raise ValueError("Changed replay inputs or prose controls")
    shared.trial.retention_summary(dict(raw, before=raw["after"], original=raw["updated"]),
                                   {"familiar": 1792, "earlier": 384})
    if collect:
        save(PIN, pin)
    return groups[KEY], raw, arm["metrics"]


def public_controls(tasks, arms, control, published):
    """Reconstruct the 3.4/3.3 verdict chain before matching an unchanged submission."""
    step = archive.archive
    older, _, _ = step.read()
    controls = shared.public_controls(tasks, arms, older, archive.previous(), step=step, prior_step=step.archive)
    items = shared.trial.submissions(tasks, shared.matrix(tasks, arms, older, control))
    votes, evidence = shared.decisions(archive.VERDICTS, items, controls, published["files"], False, published)
    if any(published[k] != v for k, v in evidence.items()):
        raise ValueError("Different 3.4 public verdicts")
    return items, votes


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if grade else json.loads(REPORT.read_text())
    published = previous()
    paths = [PIN, archive.PIN, archive.REPORT, Path(__file__), Path(archive.__file__), Path(shared.__file__)]
    stamp = files(paths)
    answers, raw, metrics = read()
    control, before, _ = archive.read()
    tasks, arms, _ = prior.repeat.original.read()
    controls = public_controls(tasks, arms, control, published)
    result, evidence = shared.compare(tasks, arms, control, before, answers, raw, controls,
                                      stamp, grade, expected, left=BASE, right=KEY, verdicts=VERDICTS)
    shared.verify_prior(result, published, earlier=archive.BASE, candidate=KEY)
    legacy = archive.recovery(published, dict(tasks, transfer=prior.transfer.cases()), answers, raw)
    if published != previous() or digest(VERDICTS) != evidence["verdicts"] or stamp != files(paths):
        raise ValueError("Changed replay evidence")
    record = dict(candidate=KEY, baseline=BASE, files=stamp, metrics=metrics, **evidence, **result, legacy=legacy)
    return worker.actions.finish(REPORT, record, grade)


if __name__ == "__main__":
    from evals.nano35_cli import cli
    cli(__doc__, PIN, read, assess, KEY)
