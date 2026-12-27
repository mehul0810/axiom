"""Replay the frozen 3.6 controls against Nano 3.7. Only --grade executes submissions."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals import nano36_history as archive, nano37_generate as generator
from evals.nano37_generate import BASE, KEY, MODELS
from evals.nano36_history import (CAP, PACKETS, SETS, STORAGE, STYLES, digest, files, old, prior, public,
                                  refs, replay, save, shared, tasks, verified, worker)

REPORT = Path(__file__).with_suffix(".json")
PIN = REPORT.with_name("nano37_history_first.json")
RUN = STORAGE / "experiment37" / "history"
PRIOR = "596586188630f35809c0e22f99cfed8d460cb3ed6ce56e41dd8592d0c5101f96"
PAIR = (BASE, KEY)
VERDICTS = {"passed", "failed", "rejected"}


def previous():
    """Verify the frozen comparison before opening any local responses."""
    record = verified(archive.REPORT, PRIOR)
    first = verified(archive.PIN, record["first"])
    stamp = first["identity"]
    exercises = record["exercises"]
    for part in (record, record["replay"], exercises, stamp):
        if part["candidate"] != BASE or part["baseline"] != archive.BASE:
            raise ValueError("Unexpected 3.6 comparison")
        for name, sha in part.get("files", {}).items():
            if digest(shared.prepare.ROOT / name) != sha:
                raise ValueError("Changed 3.6 input " + name)
    if (exercises["first"] != record["first"] or set(stamp["models"]) != set(archive.MODELS)
            or dict(stamp["model"], format="roles") != stamp["models"][BASE]
            or (exercises["positive_controls"], exercises["retention_controls"]) != (48, 168)):
        raise ValueError("Inconsistent 3.6 controls")
    return record["replay"], exercises, stamp, first


def identity(rows, prompts):
    from model.nano31 import runtime as trunk
    from model.nano37 import prepare, runtime
    _, _, control, _ = previous()
    pin = runtime.verify()
    # The comparison checkpoint and the shared trunk have distinct roles.
    if (pin["baseline"] != control["model"]["weights"] or pin["parent"] != trunk.verify()["weights"]
            or public.digest(rows) != control["tasks"] or replay.baseline.old.protocol(rows) != control["packet"]
            or public.digest(prompts) != control["prompts"] or control["cap"] != CAP
            or control["replay_cap"] != worker.generator.CAP or control["context"] != old.CONTEXT
            or control["styles"] != list(STYLES) or control["decoding"] != "greedy"):
        raise ValueError("Changed baseline, trunk or prompts")
    model = {k:pin[k] for k in ("weights", "parent")}
    models = {k:dict(model, format="roles") if k == KEY else control["models"][k] for k in MODELS}
    paths = [Path(m.__file__) for m in (archive, generator, shared, runtime, worker, worker.generator, old)]
    paths.extend([Path(__file__), prepare.PLAN, prepare.PIN, runtime.PIN, trunk.PIN, archive.PIN, archive.REPORT])
    return dict(control, candidate=KEY, baseline=BASE, model=model, models=models, files=files(paths))


def invoke(prompts):
    if not isinstance(prompts, list) or len(prompts) != 192 or any(type(p) is not str for p in prompts):
        raise ValueError("Expected 192 unlabeled prompts")
    rows = [dict(prompt=p) for p in prompts]
    generator.check(KEY, rows, CAP)
    proc = subprocess.run([sys.executable, "-IB", generator.__file__, KEY, str(CAP)], timeout=2400,
                          input=json.dumps(rows), text=True, check=True, stdout=subprocess.PIPE)
    result = json.loads(proc.stdout)
    if result["model"] != KEY or [r["index"] for r in result["rows"]] != list(range(1,193)):
        raise ValueError("Unmatched exercise responses")
    return dict(key=KEY, info=dict(result["identity"], format="roles"),
                rows=[dict(row, index=i % 48) for i,row in enumerate(result["rows"])])


def packets(suites):
    """Recover the four original generation packets. Extra probes reuse these answers."""
    names = {"30": ("30",), "31": ("31",), "wording": tasks.controls.initial.wording.MODES, "fresh": STYLES}
    groups = {}
    for key in PACKETS:
        cases = [r for name in names[key] for r in suites[name][0]]
        columns = set(MODELS) - {KEY} if key == "fresh" else {BASE}
        arms = {k:[r for name in names[key] for r in suites[name][1][k]] for k in columns}
        if len(cases) != 48 or any(len(rows) != 48 for rows in arms.values()):
            raise ValueError("Incomplete archived exercises")
        groups[key] = cases, arms
    return groups


def split(groups, arm, model):
    if len(arm["rows"]) != 192:
        raise ValueError("Incomplete exercise responses")
    combined = {}
    for i,name in enumerate(PACKETS):
        cases, before = groups[name]
        rows = old.validate(dict(arm, rows=arm["rows"][48*i:48*(i+1)]), KEY, model)
        if any(a["prompt_tokens"] != b["prompt_tokens"] for a,b in zip(before[BASE],rows,strict=True)):
            raise ValueError("Different Nano tokenization")
        combined[name] = cases, {**before, KEY:rows}
    return tasks.controls.suites(combined)


def retention():
    from model.nano37 import runtime
    return shared.retention(runtime)


def read(collect=False):
    """Resume completed phases without replacing the original observations."""
    worker.actions.start(RUN, PIN, collect)
    previous()
    baseline = archive.read()
    control = packets(baseline[3])
    prompts = [r["prompt"] for name in PACKETS for r in control[name][0]]
    groups, original = prior.repeat.original.packets()
    transfer = prior.transfer.cases()
    rows = original + transfer
    if len(rows) != 743 or len({r["id"] for r in rows}) != 743:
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
    refs.OLD.partition(outcomes, dict(groups, transfer=transfer), {KEY:arm}, [KEY])
    raw = once("retention", retention)
    shared.trial.retention_summary(dict(raw, before=raw["after"], original=raw["updated"]),
                                   {"familiar":1792, "earlier":384})
    exercises = split(control, once("exercises", lambda: invoke(prompts)), stamp["models"][KEY])
    if (set(pin["runs"]) != {"generation", "retention", "exercises"}
            or raw["lengths"] != baseline[1]["lengths"] or identity(rows, prompts) != stamp):
        raise ValueError("Changed replay inputs or prose controls")
    if collect:
        save(PIN, pin)
    return outcomes[KEY], raw, arm["metrics"], exercises, baseline


def restore_votes(previous_groups, earlier_groups, published):
    """Recover every 3.6 verdict from the original matching and changed submissions."""
    earlier = archive.previous()[1]
    checks, evidence = tasks.decisions(earlier_groups, tasks.previous()[2], earlier["first"], False, earlier)
    if any(earlier[k] != v for k,v in evidence.items()):
        raise ValueError("Changed 3.5 exercise votes")
    votes, evidence = archive.decisions(previous_groups, checks, published["first"], False, published)
    if any(published[k] != v for k,v in evidence.items()):
        raise ValueError("Changed 3.6 exercise votes")
    return votes


def decisions(groups, previous_groups, previous_votes, first, grade, expected):
    """A vote belongs to one suite, case, test set and byte-identical answer."""
    if set(groups) != set(previous_groups) or set(groups) != set(previous_votes) or len(groups) != 9:
        raise ValueError("Incomplete exercise checks")
    checks, pending = {}, {}
    for name,(cases,arms) in groups.items():
        rows, original = previous_groups[name]
        votes = previous_votes[name]["decisions"][BASE]
        ids = [c["id"] for c in cases if c["suite"] == "code"]
        if (set(arms) != (set(MODELS) if name in STYLES else set(PAIR))
                or rows != cases or any(arm != original[k] for k,arm in arms.items() if k != KEY)
                or previous_votes[name]["positive_controls"] != 24
                or len(ids) != 24 or set(ids) != set(votes) or len(votes) != 24 or set(votes.values()) - VERDICTS):
            raise ValueError("Changed archived exercises or verdicts")
        keep = {}
        for case,a,b in zip(cases,arms[BASE],arms[KEY],strict=True):
            if case["suite"] != "code":
                continue
            idx = case["id"]
            if a["answer"] == b["answer"]:
                keep[idx] = votes[idx]
            else:
                pending.setdefault(name,{})[idx] = (case["tests"], b["answer"])
        checks[name] = dict(positive_controls=24, decisions={KEY:keep})
    stamp = dict(first=first, candidate=KEY, pending=public.digest(pending))
    path = RUN / "exercise_verdicts.json"
    if grade and not path.exists():
        votes = {}
        for name,items in pending.items():
            old.grade_code(groups[name][0], {})
            votes[name] = {}
            for idx,(tests,answer) in items.items():
                source = old.admissible(answer)
                votes[name][idx] = ("rejected" if source is None else
                                    "passed" if old.execute(source, tests) else "failed")
        save(path, dict(identity=stamp, votes=votes))
    sha = digest(path) if grade else expected["verdicts"]
    evidence = verified(path, sha)
    if evidence["identity"] != stamp or set(evidence["votes"]) != set(pending):
        raise ValueError("Changed exercise evidence")
    for name,votes in evidence["votes"].items():
        if set(votes) != set(pending[name]) or set(votes.values()) - VERDICTS:
            raise ValueError("Unmatched code verdicts")
        checks[name]["decisions"][KEY].update(votes)
    n = sum(map(len,pending.values()))
    return checks, dict(verdicts=sha, reused=216-n, graded=n)


def score_exercises(groups, baseline, published, first, grade, expected):
    previous_groups, earlier = baseline[3:]
    prior_votes = restore_votes(previous_groups, earlier, published)
    votes, evidence = decisions(groups, previous_groups, prior_votes, first, grade, expected)
    # Map only the scorer's two fixed slots. Saved reports always use actual model ids.
    slots = {BASE:tasks.BASE, KEY:tasks.KEY}
    labels = {v:k for k,v in slots.items()}

    def rename(values, names):
        return {names.get(k,k):v for k,v in values.items()}

    def project(checks):
        return {k:dict(v, decisions=rename(v["decisions"],slots)) for k,v in checks.items()}

    inputs = {k:(rows,rename(arms,slots)) for k,(rows,arms) in groups.items()}
    scores, retained, status = tasks.scores(inputs,project(votes),project(prior_votes),tasks.peers.previous()[2])

    def restore(group):
        return {k:dict(v,counts=rename(v["counts"],labels)) for k,v in group.items()}

    result = dict(candidate=KEY, baseline=BASE, first=first, **evidence, positive_controls=48,
                  retention_controls=168, scores=restore(scores), retention=restore(retained),
                  code_status=rename(status,labels))
    for field in ("scores","retention"):
        if set(result[field]) != set(published[field]):
            raise ValueError("Different exercise suites")
        for name, before in published[field].items():
            row = result[field][name]
            if (row["total"] != before["total"] or KEY not in row["counts"]
                    or {k:v for k,v in row["counts"].items() if k != KEY}
                    != {k:v for k,v in before["counts"].items() if k != archive.BASE}):
                raise ValueError("Changed exercise controls")
    if any(result["code_status"][k] != published["code_status"][k] for k in MODELS if k != KEY):
        raise ValueError("Changed exercise statuses")
    return result


def public_controls(suites, arms, baseline, published):
    old_answers, _, _ = replay.read()
    controls = shared.public_controls(suites, arms, old_answers, archive.previous()[0],
                                      step=replay, prior_step=replay.archive)
    items = shared.trial.submissions(suites, shared.matrix(suites, arms, old_answers, baseline))
    votes, evidence = shared.decisions(archive.RUN/"public_verdicts.json",items,controls,
                                       published["files"],False,published)
    if any(published[k] != v for k,v in evidence.items()):
        raise ValueError("Changed historical public verdicts")
    return items, votes


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if grade else json.loads(REPORT.read_text())
    paths = [PIN, archive.PIN, archive.REPORT, Path(__file__), Path(archive.__file__),
             Path(shared.__file__), Path(tasks.__file__), Path(replay.__file__)]
    stamp = files(paths)
    first = digest(PIN)
    published, reference, _, _ = previous()
    answers, raw, metrics, groups, baseline = read()
    exercises = score_exercises(groups, baseline, reference, first, grade,
                                None if grade else expected["exercises"])
    control, before = baseline[:2]
    suites, arms, _ = prior.repeat.original.read()
    controls = public_controls(suites, arms, control, published)
    verdicts = RUN / "public_verdicts.json"
    result, evidence = shared.compare(suites, arms, control, before, answers, raw, controls,
                                      stamp, grade, None if grade else expected["replay"],
                                      left=BASE, right=KEY, verdicts=verdicts)
    shared.verify_prior(result, published, earlier=archive.BASE, candidate=KEY)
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
    print("Sequences",seq["total"],seq["before"],seq["after"],seq["gains"],seq["losses"])
    print("Prose",seq["prose"])


if __name__ == "__main__":
    if sys.argv[1:] == [KEY]:
        from model.nano37 import runtime
        json.dump(worker.collect(runtime, json.load(sys.stdin), KEY), sys.stdout, allow_nan=False)
    else:
        main()
