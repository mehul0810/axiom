"""Replay Nano 3.4r directly against sealed 3.3 responses. No flag runs a CPU recount."""
import json
from pathlib import Path

from evals import nano34_replay as protocol, nano34_recovery_worker as worker
from evals.nano34_replay import BASE, SETS, STORAGE, archive, baseline, digest, files, prior, refs, save, shared

KEY = worker.KEY
PIN = Path(__file__).with_suffix(".json")
REPORT = PIN.with_name("nano34_recovery_regression.json")
RUN = STORAGE / "experiment34" / "recovery_replay"
VERDICTS = RUN / "verdicts.json"


def identity(rows):
    protocol.previous()
    control = json.loads(archive.PIN.read_text())["identity"]
    if archive.identity(rows) != control:
        raise ValueError("Changed 3.3 replay packet")
    model = worker.model()
    if model["parent"] != control["model"]["weights"]:
        raise ValueError("Recovery must start from Nano 3.3")
    stamp = worker.sources(Path(__file__), Path(protocol.__file__), Path(shared.__file__), archive.PIN, archive.REPORT)
    return dict(candidate=KEY, baseline=BASE, model=model, files=stamp,
                packet=control["packet"], tasks=control["tasks"])


def retention():
    from model.nano34 import recovery
    return shared.retention(recovery)


def read(collect=False):
    worker.start(RUN, PIN, collect)
    tasks, original = prior.repeat.original.packets()
    further = prior.transfer.cases()
    rows = original + further
    if len(rows) != 743 or len({r["id"] for r in rows}) != 743:
        raise ValueError("Incomplete recovery inputs")
    stamp = identity(rows)
    pin = dict(identity=stamp, runs={}) if collect else json.loads(PIN.read_text())
    if pin["identity"] != stamp:
        raise ValueError("Mismatched replay identity")

    def once(name, generate):
        path = RUN / (name+".json")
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


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if grade else json.loads(REPORT.read_text())
    published = protocol.previous()
    paths = [PIN, archive.PIN, archive.REPORT, Path(__file__), Path(protocol.__file__), Path(shared.__file__)]
    stamp = files(paths)
    answers, raw, metrics = read()
    control, before, _ = archive.read()
    tasks, arms, _ = prior.repeat.original.read()
    controls = shared.public_controls(tasks, arms, control, published, step=archive, prior_step=archive.archive)
    result, evidence = shared.compare(tasks, arms, control, before, answers, raw, controls,
                                      stamp, grade, expected, left=BASE, right=KEY, verdicts=VERDICTS)
    shared.verify_prior(result, published, earlier=archive.BASE, candidate=KEY)
    legacy = protocol.recovery(published, dict(tasks, transfer=prior.transfer.cases()), answers, raw)
    if (published != protocol.previous() or digest(VERDICTS) != evidence["verdicts"]
            or files(paths) != stamp):
        raise ValueError("Changed recovery replay evidence")
    record = dict(candidate=KEY, baseline=BASE, files=stamp, metrics=metrics, **evidence, **result, legacy=legacy)
    return worker.finish(REPORT, record, grade)


if __name__ == "__main__":
    worker.cli(__doc__, PIN, read, assess)
