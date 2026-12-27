"""Grade the recovery trial against Nano 3.3. Only --grade executes changed submissions."""
import json
from pathlib import Path
import subprocess
import sys

from evals import nano34_tasks as protocol, nano34_recovery_worker as worker
from evals.nano34_tasks import BASE, CAP, PACKETS, STYLES, STORAGE, archive, digest, old, public, public_worker, save

KEY = worker.KEY
MODELS = (BASE, KEY, *archive.MODELS[2:])
PIN = Path(__file__).with_name("nano34_recovery_tasks_first.json")
REPORT = Path(__file__).with_suffix(".json")
RUN = STORAGE / "experiment34" / "recovery_tasks"
VERDICTS = RUN / "verdicts.json"


def identity():
    _, control, _ = protocol.previous()
    models = {k: dict(worker.model(), format="roles") if k == KEY else control["models"][k] for k in MODELS}
    if models[KEY]["parent"] != models[BASE]["weights"]:
        raise ValueError("Recovery must start from Nano 3.3")
    stamp = worker.sources(Path(__file__), Path(protocol.__file__), Path(archive.__file__), archive.PIN, archive.REPORT)
    return dict(candidate=KEY, baseline=BASE, models=models, files=stamp, cap=CAP,
                context=old.CONTEXT, decoding="greedy", styles=list(STYLES))


def read(collect=False):
    worker.start(RUN, PIN, collect)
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
                              input=json.dumps(prompts), text=True, check=True, stdout=subprocess.PIPE, timeout=2400)
        data = dict(inputs=stamp, arm=json.loads(proc.stdout))
    else:
        pin = dict(**stamp, answers=digest(path)) if collect else json.loads(PIN.read_text())
        if pin != dict(**stamp, answers=pin["answers"]):
            raise ValueError("Changed exercise inputs")
        data = json.loads(public_worker.verified(path, pin["answers"]))
    arm = data["arm"]
    if data["inputs"] != stamp or len(arm["rows"]) != len(prompts):
        raise ValueError("Different recovery exercises")
    result = {}
    for i, name in enumerate(PACKETS):
        rows, archived = control[name]
        outputs = old.validate(dict(arm, rows=arm["rows"][48*i:48*(i+1)]), KEY, stamp["identity"]["models"][KEY])
        if any(a["prompt_tokens"] != b["prompt_tokens"] for a, b in zip(archived[BASE], outputs, strict=True)):
            raise ValueError("Changed Nano tokenization")
        result[name] = rows, {**{k: v for k, v in archived.items() if k != archive.BASE}, KEY: outputs}
    if identity() != stamp["identity"]:
        raise ValueError("Changed models or sources")
    if new:
        save(path, data)
        pin = dict(**stamp, answers=digest(path))
    if collect:
        save(PIN, pin)
    return result


def decisions(packets, history, seal, grade, expected):
    """Store only changed verdicts. Reconstruct unchanged cases from the 3.3 execution evidence."""
    if set(packets) != set(history) or len(packets) != 9:
        raise ValueError("Incomplete exercise checks")
    checks, pending = {}, {}
    for name, (cases, arms) in packets.items():
        previous = history[name]
        ids = {r["id"] for r in cases if r["suite"] == "code"}
        if (previous["positive_controls"] != 24 or set(previous["decisions"]) != {BASE}
                or len(ids) != 24 or set(previous["decisions"][BASE]) != ids):
            raise ValueError("Unmatched archived checks")
        matched = {}
        for case, a, b in zip(cases, arms[BASE], arms[KEY], strict=True):
            if case["suite"] != "code":
                continue
            if a["answer"] == b["answer"]:
                matched[case["id"]] = previous["decisions"][BASE][case["id"]]
            else:
                pending.setdefault(name, {})[case["id"]] = (case["tests"], b["answer"])
        checks[name] = dict(positive_controls=24, decisions={KEY: matched})
    stamp = dict(first=seal, candidate=KEY, pending=public.digest(pending))
    if grade and not VERDICTS.exists():
        votes = {}
        for name, items in pending.items():
            old.grade_code(packets[name][0], {})
            votes[name] = {}
            for idx, (tests, answer) in items.items():
                code = old.admissible(answer)
                votes[name][idx] = "rejected" if code is None else "passed" if old.execute(code, tests) else "failed"
        save(VERDICTS, dict(identity=stamp, votes=votes))
    sha = digest(VERDICTS) if grade else expected["verdicts"]
    evidence = json.loads(public_worker.verified(VERDICTS, sha))
    if evidence["identity"] != stamp or set(evidence["votes"]) != set(pending):
        raise ValueError("Changed exercise evidence")
    for name, votes in evidence["votes"].items():
        if set(votes) != set(pending[name]):
            raise ValueError("Unmatched code verdicts")
        checks[name]["decisions"][KEY].update(votes)
    changed = sum(map(len, pending.values()))
    return checks, dict(verdicts=sha, reused=216-changed, graded=changed)


def scores(packets, checks, history, peers, published):
    """Use the original scorer's temporary candidate slot only inside this function."""
    inputs, votes = {}, {}
    for name, (rows, arms) in packets.items():
        if (set(arms) != (set(MODELS) if name in STYLES else {BASE, KEY})
                or set(checks[name]["decisions"]) != {KEY}):
            raise ValueError("Unexpected candidate labels")
        inputs[name] = rows, {protocol.KEY if k == KEY else k: v for k, v in arms.items()}
        votes[name] = dict(checks[name], decisions={protocol.KEY: checks[name]["decisions"][KEY]})
    combined, retained, status = protocol.scores(inputs, votes, history, peers)
    protocol.verify_prior(dict(scores=combined, retention=retained, code_status=status), published)

    def restore(values):
        return {KEY if k == protocol.KEY else k: v for k, v in values.items()}

    def rename(group):
        return {name: dict(row, counts=restore(row["counts"])) for name, row in group.items()}

    return rename(combined), rename(retained), restore(status)


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    seal = digest(PIN)
    packets = archive.archive.suites(read())
    published, _, history = protocol.previous()
    _, _, peers = archive.previous()
    if seal != digest(PIN):
        raise ValueError("Changed recovery submissions")
    checks, evidence = decisions(packets, history, seal, grade, None if grade else json.loads(REPORT.read_text()))
    combined, retained, status = scores(packets, checks, history, peers, published)
    if (identity() != json.loads(PIN.read_text())["identity"] or seal != digest(PIN)
            or digest(VERDICTS) != evidence["verdicts"]):
        raise ValueError("Changed exercise evidence")
    record = dict(candidate=KEY, baseline=BASE, first=seal, **evidence, positive_controls=48,
                  retention_controls=168, scores=combined, retention=retained, code_status=status)
    return worker.finish(REPORT, record, grade)


if __name__ == "__main__":
    worker.cli(__doc__, PIN, read, assess)
