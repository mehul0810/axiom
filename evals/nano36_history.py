"""Compare Nano 3.6 against frozen 3.5 and peer controls. Only --grade runs code."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals import nano35_replay as replay, nano35_tasks as tasks, nano36_generate as generator
from evals.nano36_generate import BASE, KEY, MODELS
from evals.nano35_replay import SETS, STORAGE, digest, files, prior, refs, save, shared
from evals.nano35_tasks import CAP, PACKETS, STYLES, old, public, public_worker, worker

REPORT = Path(__file__).with_suffix(".json")
PIN = REPORT.with_name("nano36_history_first.json")
RUN = STORAGE / "experiment36" / "history"
REPLAY_SHA = "98801895cc3b7c5fa2670b121f68f7a96e65a2862ebb23e82b31d0571131f351"
TASKS_SHA = "bec1c738532c60ca8a1695c261830ecaf26b958b743fd03432f660cdc6a3547a"


def verified(path, sha):
    return json.loads(public_worker.verified(path, sha))


def previous():
    """Check pinned public evidence before opening local responses."""
    history = verified(replay.REPORT, REPLAY_SHA)
    exercises = verified(tasks.REPORT, TASKS_SHA)
    inputs = verified(replay.PIN, history["files"][str(replay.PIN.relative_to(shared.prepare.ROOT))])
    controls = verified(tasks.PIN, exercises["first"])
    for record in (history, exercises, inputs["identity"], controls["identity"]):
        if record["candidate"] != BASE or record["baseline"] != replay.BASE:
            raise ValueError("Unexpected 3.5 comparison")
        for name, expected in record.get("files", {}).items():
            if digest(shared.prepare.ROOT / name) != expected:
                raise ValueError("Changed 3.5 dependency " + name)
    if (set(controls["identity"]["models"]) != set(tasks.MODELS)
            or dict(inputs["identity"]["model"], format="roles") != controls["identity"]["models"][BASE]
            or (exercises["positive_controls"], exercises["retention_controls"]) != (48, 168)):
        raise ValueError("Unmatched 3.5 controls")
    return history, exercises, inputs["identity"], controls


def identity(rows, prompts):
    from model.nano36 import prepare, runtime
    _, _, packet, controls = previous()
    model = worker.identity(runtime)
    if (replay.identity(rows) != packet or tasks.identity() != controls["identity"]
            or public.digest(prompts) != controls["prompts"]
            or model["parent"] != packet["model"]["weights"]):
        raise ValueError("Changed 3.5 packet or parent")
    models = {k: dict(model, format="roles") if k == KEY else controls["identity"]["models"][k]
              for k in MODELS}
    paths = [Path(m.__file__) for m in (replay, tasks, shared, generator, worker.generator, old, runtime)]
    paths.extend([Path(__file__), prepare.PIN, prepare.PLAN, runtime.PIN, replay.PIN, replay.REPORT,
                  tasks.PIN, tasks.REPORT])
    return dict(candidate=KEY, baseline=BASE, model=model, models=models, packet=packet["packet"],
                tasks=packet["tasks"], prompts=controls["prompts"], cap=CAP, replay_cap=worker.generator.CAP,
                decoding="greedy",
                context=old.CONTEXT, styles=list(STYLES), files=files(paths))


def invoke(prompts):
    """Run the shared prompt-only worker and convert global indices to per-packet indices."""
    if not isinstance(prompts, list) or len(prompts) != 192 or any(type(q) is not str for q in prompts):
        raise ValueError("Expected 192 unlabeled prompts")
    packet = [dict(prompt=q) for q in prompts]
    generator.check(KEY, packet, CAP)
    proc = subprocess.run([sys.executable, "-IB", generator.__file__, KEY, str(CAP)], timeout=2400,
                          input=json.dumps(packet), text=True, check=True, stdout=subprocess.PIPE)
    result = json.loads(proc.stdout)
    if result["model"] != KEY or [r["index"] for r in result["rows"]] != list(range(1, 193)):
        raise ValueError("Unmatched exercise responses")
    return dict(key=KEY, info=dict(result["identity"], format="roles"),
                rows=[dict(row, index=i % 48) for i, row in enumerate(result["rows"])])


def retention():
    from model.nano36 import runtime
    return shared.retention(runtime)


def split(control, arm, model):
    if len(arm["rows"]) != 192:
        raise ValueError("Incomplete exercise responses")
    groups = {}
    for i, name in enumerate(PACKETS):
        rows, archived = control[name]
        outputs = old.validate(dict(arm, rows=arm["rows"][48*i:48*(i+1)]), KEY, model)
        if any(a["prompt_tokens"] != b["prompt_tokens"] for a, b in zip(archived[BASE], outputs, strict=True)):
            raise ValueError("Different Nano tokenization")
        groups[name] = rows, {**{k: v for k, v in archived.items() if k != tasks.BASE}, KEY: outputs}
    return tasks.controls.suites(groups)


def read(collect=False):
    """Keep first responses local. A restart reuses each completed phase."""
    worker.actions.start(RUN, PIN, collect)
    previous()
    control = tasks.read()
    if set(control) != set(PACKETS) or any(len(rows) != 48 for rows, _ in control.values()):
        raise ValueError("Incomplete exercise packet")
    prompts = [row["prompt"] for name in PACKETS for row in control[name][0]]
    groups, original = prior.repeat.original.packets()
    transfer = prior.transfer.cases()
    rows = original + transfer
    if len(rows) != 743 or len({row["id"] for row in rows}) != 743:
        raise ValueError("Incomplete replay packet")
    stamp = identity(rows, prompts)
    pin = dict(identity=stamp, runs={}) if collect else json.loads(PIN.read_text())
    if pin["identity"] != stamp:
        raise ValueError("Changed replay inputs")

    def once(name, generate):
        path = RUN / (name + ".json")
        if collect and not path.exists():
            print("Collecting", KEY, name, flush=True)
            save(path, dict(identity=stamp, run=generate()))
        return replay.baseline.once(RUN, name, generate, pin, collect)

    arm = once("generation", lambda: refs.previous.runner.invoke(sys.modules[__name__], rows, KEY))
    shared.validate(rows, arm, stamp, key=KEY)
    outcomes = {KEY: {}}
    refs.OLD.partition(outcomes, dict(groups, transfer=transfer), {KEY: arm}, [KEY])
    raw = once("retention", retention)
    shared.trial.retention_summary(dict(raw, before=raw["after"], original=raw["updated"]),
                                   {"familiar": 1792, "earlier": 384})
    exercises = once("exercises", lambda: invoke(prompts))
    packets = split(control, exercises, stamp["models"][KEY])
    if (set(pin["runs"]) != {"generation", "retention", "exercises"}
            or len(raw["lengths"]) != 331 or sum(raw["lengths"]) != 36217
            or identity(rows, prompts) != stamp):
        raise ValueError("Changed inputs or prose controls")
    if collect:
        save(PIN, pin)
    return outcomes[KEY], raw, arm["metrics"], packets, tasks.controls.suites(control)


def decisions(packets, history, first, grade, expected):
    """Reuse a verdict only on the same case with an identical complete submission."""
    if set(packets) != set(history) or len(history) != 9:
        raise ValueError("Incomplete exercise checks")
    checks, pending = {}, {}
    for name, (cases, arms) in packets.items():
        previous_votes = history[name]["decisions"][BASE]
        ids = {r["id"] for r in cases if r["suite"] == "code"}
        if history[name]["positive_controls"] != 24 or len(ids) != 24 or set(previous_votes) != ids:
            raise ValueError("Unmatched archived checks")
        matched = {}
        for case, a, b in zip(cases, arms[BASE], arms[KEY], strict=True):
            if case["suite"] == "code":
                idx = case["id"]
                if a["answer"] == b["answer"]:
                    matched[idx] = previous_votes[idx]
                else:
                    pending.setdefault(name, {})[idx] = (case["tests"], b["answer"])
        checks[name] = dict(positive_controls=24, decisions={KEY: matched})
    stamp = dict(first=first, candidate=KEY, pending=public.digest(pending))
    path = RUN / "exercise_verdicts.json"
    if grade and not path.exists():
        votes = {}
        for name, items in pending.items():
            old.grade_code(packets[name][0], {})
            votes[name] = {}
            for idx, (tests, answer) in items.items():
                source = old.admissible(answer)
                votes[name][idx] = ("rejected" if source is None else
                                    "passed" if old.execute(source, tests) else "failed")
        save(path, dict(identity=stamp, votes=votes))
    sha = digest(path) if grade else expected["verdicts"]
    evidence = verified(path, sha)
    if evidence["identity"] != stamp or set(evidence["votes"]) != set(pending):
        raise ValueError("Changed exercise evidence")
    for name, votes in evidence["votes"].items():
        if set(votes) != set(pending[name]) or set(votes.values()) - {"passed", "failed", "rejected"}:
            raise ValueError("Unmatched code verdicts")
        checks[name]["decisions"][KEY].update(votes)
    changed = sum(map(len, pending.values()))
    return checks, dict(verdicts=sha, reused=216-changed, graded=changed)


def score_exercises(packets, control, published, first, grade, expected):
    """Restore 3.5 decisions from its verified 3.4 verdicts plus its changed cases."""
    _, _, earlier = tasks.previous()
    previous_checks, info = tasks.decisions(control, earlier, published["first"], False, published)
    if any(published[k] != v for k, v in info.items()):
        raise ValueError("Changed 3.5 exercise votes")
    checks, evidence = decisions(packets, previous_checks, first, grade, expected)
    _, _, peer_checks = tasks.peers.previous()
    # Translate the two Nano labels for the frozen scorer only. Never persist these slots.
    columns = {BASE: tasks.BASE, KEY: tasks.KEY}
    inputs, current, before = {}, {}, {}
    for name, (rows, arms) in packets.items():
        if set(arms) != (set(MODELS) if name in STYLES else set(columns)):
            raise ValueError("Changed exercise models")
        inputs[name] = rows, {columns.get(k, k): v for k, v in arms.items()}
        current[name] = dict(checks[name], decisions={tasks.KEY: checks[name]["decisions"][KEY]})
        before[name] = dict(previous_checks[name], decisions={tasks.BASE: previous_checks[name]["decisions"][BASE]})
    scores, retained, status = tasks.scores(inputs, current, before, peer_checks)
    labels = {v:k for k,v in columns.items()}

    def restore(values):
        return {labels.get(k, k): v for k, v in values.items()}

    def group(rows):
        return {k: dict(row, counts=restore(row["counts"])) for k, row in rows.items()}

    result = dict(candidate=KEY, baseline=BASE, first=first, **evidence, positive_controls=48,
                  retention_controls=168, scores=group(scores), retention=group(retained), code_status=restore(status))
    for field in ("scores", "retention"):
        if set(result[field]) != set(published[field]):
            raise ValueError("Changed exercise suites")
        for name, row in published[field].items():
            now = result[field][name]
            other = {k: v for k, v in row["counts"].items() if k != tasks.BASE}
            if (now["total"] != row["total"] or KEY not in now["counts"]
                    or {k: v for k, v in now["counts"].items() if k != KEY} != other):
                raise ValueError("Changed exercise controls")
    if any(result["code_status"][k] != published["code_status"][k] for k in MODELS if k != KEY):
        raise ValueError("Changed exercise statuses")
    return result


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if grade else json.loads(REPORT.read_text())
    paths = [PIN, replay.PIN, replay.REPORT, tasks.PIN, tasks.REPORT, Path(__file__),
             Path(shared.__file__), Path(tasks.__file__), Path(replay.__file__)]
    stamp = files(paths)
    first = digest(PIN)
    published, reference, _, _ = previous()
    answers, raw, metrics, packets, archived = read()
    exercises = score_exercises(packets, archived, reference, first, grade,
                                None if grade else expected["exercises"])
    control, before, _ = replay.read()
    suites, arms, _ = prior.repeat.original.read()
    controls = shared.public_controls(suites, arms, control, published, step=replay, prior_step=replay.archive)
    verdicts = RUN / "public_verdicts.json"
    result, evidence = shared.compare(suites, arms, control, before, answers, raw, controls,
                                      stamp, grade, None if grade else expected["replay"],
                                      left=BASE, right=KEY, verdicts=verdicts)
    shared.verify_prior(result, published, earlier=replay.BASE, candidate=KEY)
    legacy = replay.archive.recovery(published, dict(suites, transfer=prior.transfer.cases()), answers, raw)
    if (previous()[:2] != (published, reference) or digest(verdicts) != evidence["verdicts"]
            or digest(RUN / "exercise_verdicts.json") != exercises["verdicts"]
            or first != digest(PIN) or stamp != files(paths)):
        raise ValueError("Changed history evidence")
    history = dict(candidate=KEY, baseline=BASE, files=stamp, metrics=metrics, **evidence, **result, legacy=legacy)
    record = dict(candidate=KEY, baseline=BASE, first=first, files=stamp, replay=history, exercises=exercises)
    return worker.actions.finish(REPORT, record, grade)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--collect", action="store_true", help="record first responses once on MLX")
    action.add_argument("--grade", action="store_true", help="grade changed submissions in isolation")
    args = parser.parse_args()
    if args.collect:
        read(True)
        print("Sealed", KEY, digest(PIN))
        return
    record = assess(args.grade)
    print("Set total", BASE, KEY, "gains losses")
    for group in (record["replay"]["scores"], record["exercises"]["scores"], record["exercises"]["retention"]):
        for name, row in group.items():
            if "counts" in row:
                print(name, row["total"], row["counts"][BASE], row["counts"][KEY],
                      row["raw"]["gains"], row["raw"]["losses"])
    seq = record["replay"]["retention"]
    print("Sequences", seq["total"], seq["before"], seq["after"], seq["gains"], seq["losses"])
    print("Prose", seq["prose"])


if __name__ == "__main__":
    if sys.argv[1:] == [KEY]:
        from model.nano36 import runtime
        json.dump(worker.collect(runtime, json.load(sys.stdin), KEY), sys.stdout, allow_nan=False)
    else:
        main()
