"""Recount coding and arithmetic against Nano 3.4. Only --grade can execute code."""
import json
from pathlib import Path
import subprocess
import sys

from evals import nano32_confirm_tasks as controls, nano33_tasks as peers
from evals import nano34_tasks as archive, nano35_worker as worker
from evals.nano34_tasks import CAP, PACKETS, STYLES, STORAGE, digest, old, public, public_worker, save

KEY, BASE = worker.KEY, archive.KEY
MODELS = (BASE, KEY, *archive.MODELS[2:])
PIN = Path(__file__).with_name("nano35_tasks_first.json")
REPORT = Path(__file__).with_suffix(".json")
RUN = STORAGE / "experiment35" / "tasks"
VERDICTS = RUN / "verdicts.json"
ARCHIVE_SHA = "b6f055cece5a47087b3c39e46430d23e7857e0ec4ff488ae5de6fa6e929b76bb"


def previous():
    report = json.loads(public_worker.verified(archive.REPORT, ARCHIVE_SHA))
    pin = json.loads(public_worker.verified(archive.PIN, report["first"]))
    votes = json.loads(public_worker.verified(archive.VERDICTS, report["verdicts"]))
    if (votes["first"] != report["first"] or report["candidate"] != BASE or report["baseline"] != archive.BASE
            or pin["identity"]["candidate"] != BASE or set(pin["identity"]["models"]) != set(archive.MODELS)
            or (report["positive_controls"], report["retention_controls"]) != (48, 168)):
        raise ValueError("Changed 3.4 grading or first responses")
    return report, pin["identity"], votes["checks"]


def identity():
    _, control, _ = previous()
    models = {k: dict(worker.model(), format="roles") if k == KEY else control["models"][k] for k in MODELS}
    if models[KEY]["parent"] != models[BASE]["weights"]:
        raise ValueError("Different 3.4 parent")
    paths = [Path(m.__file__) for m in (archive, peers, controls, old)]
    return dict(candidate=KEY, baseline=BASE, models=models, cap=CAP, context=old.CONTEXT, decoding="greedy",
                styles=list(STYLES), files=worker.sources(Path(__file__), archive.PIN, archive.REPORT, *paths))


def read(collect=False):
    worker.actions.start(RUN, PIN, collect)
    control = archive.read()
    if set(control) != set(PACKETS) or any(len(rows) != 48 for rows, _ in control.values()):
        raise ValueError("Incomplete exercise packet")
    prompts = [row["prompt"] for name in PACKETS for row in control[name][0]]
    stamp = dict(identity=identity(), prompts=public.digest(prompts))
    path = RUN / "answers.json"
    new = collect and not path.exists()
    if new:
        print("Collecting", KEY, len(prompts), flush=True)
        proc = subprocess.run([sys.executable, "-IB", worker.__file__, "--exercises", KEY], timeout=2400,
                              input=json.dumps(prompts), text=True, check=True, stdout=subprocess.PIPE)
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
    """Reuse only identical responses to the same tests. Store changed verdicts once."""
    if set(packets) != set(history) or len(history) != 9:
        raise ValueError("Incomplete exercise checks")
    checks, pending = {}, {}
    for name, (cases, arms) in packets.items():
        prior = history[name]
        ids = {r["id"] for r in cases if r["suite"] == "code"}
        if (prior["positive_controls"] != 24 or set(prior["decisions"]) != {BASE}
                or len(ids) != 24 or set(prior["decisions"][BASE]) != ids):
            raise ValueError("Unmatched archived checks")
        matched = {}
        for case, a, b in zip(cases, arms[BASE], arms[KEY], strict=True):
            if case["suite"] != "code":
                continue
            idx = case["id"]
            if a["answer"] == b["answer"]:
                matched[idx] = prior["decisions"][BASE][idx]
            else:
                pending.setdefault(name, {})[idx] = (case["tests"], b["answer"])
        checks[name] = dict(positive_controls=24, decisions={KEY: matched})
    stamp = dict(first=seal, candidate=KEY, pending=public.digest(pending))
    if grade and not VERDICTS.exists():
        votes = {}
        for name, items in pending.items():
            old.grade_code(packets[name][0], {})
            votes[name] = {}
            for idx, (tests, answer) in items.items():
                source = old.admissible(answer)
                votes[name][idx] = "rejected" if source is None else "passed" if old.execute(source, tests) else "failed"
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


def scores(packets, checks, history, peers):
    """Project the paired columns into the frozen scorer and restore their true names."""
    labels = {BASE: archive.BASE, KEY: archive.KEY}
    inputs, current, before = {}, {}, {}
    for name, (rows, arms) in packets.items():
        if (set(arms) != (set(MODELS) if name in STYLES else set(labels))
                or set(checks[name]["decisions"]) != {KEY} or set(history[name]["decisions"]) != {BASE}):
            raise ValueError("Unexpected model labels")
        inputs[name] = rows, {labels.get(k, k): v for k, v in arms.items()}
        current[name] = dict(checks[name], decisions={archive.KEY: checks[name]["decisions"][KEY]})
        before[name] = dict(history[name], decisions={archive.BASE: history[name]["decisions"][BASE]})
    combined, retained, status = archive.scores(inputs, current, before, peers)
    reverse = {v: k for k, v in labels.items()}

    def restore(values):
        return {reverse.get(k, k): v for k, v in values.items()}

    def rename(group):
        return {name: dict(row, counts=restore(row["counts"])) for name, row in group.items()}

    return rename(combined), rename(retained), restore(status)


def verify_prior(result, report):
    for group in ("scores", "retention"):
        if set(result[group]) != set(report[group]):
            raise ValueError("Different exercise groups")
        for name, before in report[group].items():
            after = result[group][name]
            controls = {k: v for k, v in before["counts"].items() if k != archive.BASE}
            if (after["total"] != before["total"] or KEY not in after["counts"]
                    or controls != {k: v for k, v in after["counts"].items() if k != KEY}):
                raise ValueError("Different baseline exercise scores")
    if any(result["code_status"][k] != report["code_status"][k] for k in MODELS if k != KEY):
        raise ValueError("Different baseline code status")


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    first = digest(PIN)
    packets = controls.suites(read())
    published, _, history = previous()
    _, _, peer_checks = peers.previous()
    if first != digest(PIN):
        raise ValueError("Changed first responses")
    checks, evidence = decisions(packets, history, first, grade, None if grade else json.loads(REPORT.read_text()))
    combined, retained, status = scores(packets, checks, history, peer_checks)
    record = dict(candidate=KEY, baseline=BASE, first=first, **evidence, positive_controls=48,
                  retention_controls=168, scores=combined, retention=retained, code_status=status)
    verify_prior(record, published)
    if (identity() != json.loads(PIN.read_text())["identity"] or first != digest(PIN)
            or digest(VERDICTS) != evidence["verdicts"]):
        raise ValueError("Changed exercise evidence")
    return worker.actions.finish(REPORT, record, grade)


if __name__ == "__main__":
    from evals.nano35_cli import cli
    cli(__doc__, PIN, read, assess, KEY)
