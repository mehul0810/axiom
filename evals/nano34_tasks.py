"""Compare first responses to the 3.3 coding and arithmetic controls. Only --grade may execute code."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from evals import nano33_tasks as archive, nano34_replay_worker as worker
from evals.nano33_tasks import CAP, PACKETS, STYLES, STORAGE, digest, files, old, public, public_worker, save

BASE, KEY = archive.KEY, worker.KEY
MODELS = (BASE, KEY, *archive.MODELS[2:])
PIN = Path(__file__).with_name("nano34_tasks_first.json")
REPORT = Path(__file__).with_suffix(".json")
RUN = STORAGE / "experiment34" / "tasks"
VERDICTS = RUN / "verdicts.json"
ARCHIVE_SHA = "7c3c1061d2d44f26ee839ab8f2cd6535900b35c2c53497b98d5160f89378777a"


def previous():
    report = json.loads(public_worker.verified(archive.REPORT, ARCHIVE_SHA))
    pin = json.loads(public_worker.verified(archive.PIN, report["first"]))
    votes = json.loads(public_worker.verified(archive.VERDICTS, report["verdicts"]))
    if (votes["first"] != report["first"] or report["candidate"] != BASE or report["baseline"] != archive.BASE
            or pin["identity"]["candidate"] != BASE or set(pin["identity"]["models"]) != set(archive.MODELS)
            or (report["positive_controls"], report["retention_controls"]) != (48, 168)):
        raise ValueError("Changed 3.3 grading or first responses")
    return report, pin["identity"], votes["checks"]


def identity():
    from model.nano34 import prepare, runtime
    _, control, _ = previous()
    models = {k: worker.candidate_id() if k == KEY else control["models"][k] for k in MODELS}
    paths = [Path(__file__), Path(worker.__file__), Path(runtime.__file__), runtime.PIN,
             prepare.PIN, prepare.PLAN, Path(archive.__file__), archive.PIN, archive.REPORT]
    return dict(candidate=KEY, baseline=BASE, models=models, files=files(paths), cap=CAP,
                context=old.CONTEXT, decoding="greedy", styles=list(STYLES))


def read(collect=False):
    if collect:
        if PIN.exists():
            raise FileExistsError(PIN)
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    # The 3.3 reader verifies its own model, task records, peer identities and sealed responses.
    control = archive.read()
    if set(control) != set(PACKETS) or any(len(rows) != 48 for rows, _ in control.values()):
        raise ValueError("Incomplete exercise packet")
    prompts = [row["prompt"] for name in PACKETS for row in control[name][0]]
    stamp = dict(identity=identity(), prompts=public.digest(prompts))
    path = RUN / "answers.json"
    new = collect and not path.exists()
    if new:
        print("Collecting", KEY, len(prompts), flush=True)
        proc = subprocess.run([sys.executable, "-IB", worker.__file__, "--exercises", KEY],
                              input=json.dumps(prompts), text=True, check=True,
                              stdout=subprocess.PIPE, timeout=2400)
        data = dict(inputs=stamp, arm=json.loads(proc.stdout))
    else:
        pin = dict(**stamp, answers=digest(path)) if collect else json.loads(PIN.read_text())
        if pin != dict(**stamp, answers=pin["answers"]):
            raise ValueError("Changed exercise inputs")
        data = json.loads(public_worker.verified(path, pin["answers"]))
    arm = data["arm"]
    if data["inputs"] != stamp or len(arm["rows"]) != len(prompts):
        raise ValueError("Changed exercise responses")
    result = {}
    for i, name in enumerate(PACKETS):
        rows, archived = control[name]
        outputs = old.validate(dict(arm, rows=arm["rows"][48*i:48*(i+1)]), KEY, stamp["identity"]["models"][KEY])
        if any(a["prompt_tokens"] != b["prompt_tokens"] for a, b in zip(archived[BASE], outputs, strict=True)):
            raise ValueError("Changed Nano tokenization")
        arms = {k: v for k, v in archived.items() if k != archive.BASE}
        result[name] = rows, {**arms, KEY: outputs}
    if identity() != stamp["identity"]:
        raise ValueError("Changed models or sources")
    if new:
        save(path, data)
        pin = dict(**stamp, answers=digest(path))
    if collect:
        save(PIN, pin)
    return result


def decisions(packets, history, seal, grade, expected):
    """Reuse only identical strings on the same sealed case and test group, including extra probes."""
    if set(packets) != set(history) or len(packets) != 9:
        raise ValueError("Incomplete exercise checks")
    checks, pending = {}, {}
    for name, (cases, arms) in packets.items():
        vote = history[name]
        if vote["positive_controls"] != 24 or set(vote["decisions"]) != {BASE}:
            raise ValueError("Unmatched archived checks")
        control = vote["decisions"][BASE]
        matched = {}
        ids = {r["id"] for r in cases if r["suite"] == "code"}
        if len(ids) != 24 or set(control) != ids:
            raise ValueError("Missing reference checks")
        for row, before, after in zip(cases, arms[BASE], arms[KEY], strict=True):
            if row["suite"] != "code":
                continue
            if before["answer"] == after["answer"]:
                matched[row["id"]] = control[row["id"]]
            else:
                pending.setdefault(name, []).append((row, after["answer"]))
        checks[name] = dict(positive_controls=24, decisions={KEY: matched})
    if grade and not VERDICTS.exists():
        for name, changed in pending.items():
            cases = packets[name][0]
            # Run every reference for the affected suite before accepting a new submission.
            old.grade_code(cases, {})
            for row, answer in changed:
                code = old.admissible(answer)
                verdict = "rejected" if code is None else "passed" if old.execute(code, row["tests"]) else "failed"
                checks[name]["decisions"][KEY][row["id"]] = verdict
        save(VERDICTS, dict(first=seal, checks=checks))
    sha = digest(VERDICTS) if grade else expected["verdicts"]
    evidence = json.loads(public_worker.verified(VERDICTS, sha))
    if evidence["first"] != seal or set(evidence["checks"]) != set(checks):
        raise ValueError("Changed exercise evidence")
    for name, vote in checks.items():
        saved = evidence["checks"][name]["decisions"][KEY]
        if any(saved[i] != v for i, v in vote["decisions"][KEY].items()):
            raise ValueError("Different verdict for an unchanged submission")
    changed = sum(map(len, pending.values()))
    return evidence["checks"], dict(verdicts=sha, reused=216-changed, graded=changed)


def scores(packets, checks, history, peers):
    """Use the frozen two-column scorer for 3.3 and 3.4, then restore their true labels."""
    if set(peers) != set(packets) or set(checks) != set(packets):
        raise ValueError("Different exercise groups")
    slots = {BASE: archive.BASE, KEY: archive.KEY}
    inputs, current, previous = {}, {}, {}
    for name, (rows, arms) in packets.items():
        expected = set(MODELS) if name in STYLES else {BASE, KEY}
        if (set(arms) != expected or checks[name]["positive_controls"] != 24
                or set(checks[name]["decisions"]) != {KEY}):
            raise ValueError("Unmatched models or checks")
        inputs[name] = rows, {slots.get(k, k): v for k, v in arms.items()}
        current[name] = dict(positive_controls=24, decisions={archive.KEY: checks[name]["decisions"][KEY]})
        # 3.3 archived only its own verdicts. Its peers remain in the original confirmation file.
        decisions = {archive.BASE: history[name]["decisions"][BASE]}
        if name in STYLES:
            if peers[name]["positive_controls"] != 24:
                raise ValueError("Unmatched peer checks")
            decisions.update({k: v for k, v in peers[name]["decisions"].items() if k != archive.BASE})
        previous[name] = dict(positive_controls=24, decisions=decisions)
    combined, retained, status = archive.scores(inputs, current, previous)
    labels = {v: k for k, v in slots.items()}

    def rename(values):
        return {labels.get(k, k): v for k, v in values.items()}

    def restore(group):
        return {name: dict(row, counts=rename(row["counts"])) for name, row in group.items()}

    return restore(combined), restore(retained), rename(status)


def verify_prior(result, report):
    for group in ("scores", "retention"):
        if set(report[group]) != set(result[group]):
            raise ValueError("Changed exercise suites")
        for name, row in report[group].items():
            now = result[group][name]
            targets = {k: v for k, v in row["counts"].items() if k != archive.BASE}
            if (now["total"] != row["total"] or KEY not in now["counts"]
                    or {k: n for k, n in now["counts"].items() if k != KEY} != targets):
                raise ValueError("Changed baseline exercise scores")
    for k in MODELS:
        if k != KEY and result["code_status"][k] != report["code_status"][k]:
            raise ValueError("Changed baseline code status")


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    seal = digest(PIN)
    packets = archive.archive.suites(read())
    report, _, history = previous()
    _, _, peers = archive.previous()
    if seal != digest(PIN):
        raise ValueError("Changed submissions")
    checks, evidence = decisions(packets, history, seal, grade, None if grade else json.loads(REPORT.read_text()))
    combined, retained, status = scores(packets, checks, history, peers)
    record = dict(candidate=KEY, baseline=BASE, first=seal, **evidence, positive_controls=48,
                  retention_controls=168, scores=combined, retention=retained, code_status=status)
    verify_prior(record, report)
    if (identity() != json.loads(PIN.read_text())["identity"] or seal != digest(PIN)
            or digest(VERDICTS) != evidence["verdicts"]):
        raise ValueError("Changed exercise evidence")
    if grade:
        save(REPORT, record)
    if json.loads(REPORT.read_text()) != record:
        raise ValueError("Different exercise recount")
    for group in ("scores", "retention"):
        for name, row in record[group].items():
            print(group, name, "of", row["total"], row["counts"],
                  "gains", row["raw"]["gains"], "losses", row["raw"]["losses"])
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--collect", action="store_true")
    action.add_argument("--grade", action="store_true")
    args = parser.parse_args()
    if args.collect:
        read(True)
        print("Sealed", KEY, digest(PIN))
    else:
        assess(args.grade)
