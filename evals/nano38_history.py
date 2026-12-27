"""Recount first answers against Nano 3.7 and three peers. Only --grade runs submissions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals import nano37_history as archive, nano38_generate as generator
from evals.nano38_generate import BASE, KEY, MODELS
from evals.nano37_history import (CAP, PACKETS, SETS, STORAGE, STYLES, VERDICTS, digest, files,
                                  old, prior, public, refs, replay, save, shared, tasks, verified, worker)

REPORT = Path(__file__).with_suffix(".json")
PIN = REPORT.with_name("nano38_history_first.json")
RUN = STORAGE / "experiment38" / "history"
PRIOR = "1b2affd00bc3689c2b6555295276df838cd60a0dcf090eadb82e6d84b40022a1"
TRUNK = "9637b51e7c6b4c9e526f6b597015b4bcc0a66010de6c34697604671294c17fe5"
PAIR = (BASE, KEY)


def previous():
    """Check public evidence before opening the corresponding private responses."""
    record = verified(archive.REPORT, PRIOR)
    first = verified(archive.PIN, record["first"])
    stamp, history, exercises = first["identity"], record["replay"], record["exercises"]
    for part in (record, history, exercises, stamp):
        if part["candidate"] != BASE or part["baseline"] != archive.BASE:
            raise ValueError("Unexpected comparison labels")
        for name, sha in part.get("files", {}).items():
            if digest(shared.prepare.ROOT / name) != sha:
                raise ValueError("Changed 3.7 input " + name)
    trunk = verified(shared.baseline.PIN, TRUNK)["identity"]
    if (stamp["model"]["parent"] != trunk["model"]["weights"] or stamp["packet"] != trunk["packet"]
            or stamp["tasks"] != trunk["tasks"] or dict(stamp["model"], format="roles") != stamp["models"][BASE]
            or set(stamp["models"]) != set(archive.MODELS) or MODELS[2:] != archive.MODELS[2:]
            or exercises["first"] != record["first"] or history["files"] != record["files"]
            or set(first["runs"]) != {"generation", "retention", "exercises"}):
        raise ValueError("Inconsistent 3.7 controls")
    return history, exercises, stamp, first


def identity(rows, prompts):
    from model.nano38 import prepare, runtime
    control = previous()[2]
    pin = runtime.verify()
    if (pin["baseline"] != control["model"]["weights"] or pin["parent"] != pin["baseline"]
            or pin["base"] != control["model"]["parent"] or public.digest(rows) != control["tasks"]
            or shared.baseline.old.protocol(rows) != control["packet"] or public.digest(prompts) != control["prompts"]
            or control["cap"] != CAP or control["replay_cap"] != worker.generator.CAP
            or control["context"] != old.CONTEXT or control["styles"] != list(STYLES)
            or control["decoding"] != "greedy"):
        raise ValueError("Changed baseline, language model or prompts")
    model = generator.identity(KEY, pin)
    models = {k: dict(model, format="roles") if k == KEY else control["models"][k] for k in MODELS}
    modules = (archive, generator, shared, runtime, worker, worker.generator, worker.actions, old)
    paths = [Path(m.__file__) for m in modules]
    paths.extend([Path(__file__), prepare.PLAN, prepare.PIN, runtime.PIN, archive.PIN, archive.REPORT,
                  shared.baseline.PIN])
    return dict(control, candidate=KEY, baseline=BASE, model=model, models=models, files=files(paths))


def invoke(prompts):
    if not isinstance(prompts, list) or len(prompts) != 192 or any(type(p) is not str for p in prompts):
        raise ValueError("Expected 192 unlabeled prompts")
    rows = [dict(prompt=p) for p in prompts]
    generator.check(KEY, rows, CAP)
    proc = subprocess.run([sys.executable, "-IB", generator.__file__, KEY, str(CAP)], timeout=2400,
                          input=json.dumps(rows), text=True, check=True, stdout=subprocess.PIPE)
    result = json.loads(proc.stdout)
    if result["model"] != KEY or [r["index"] for r in result["rows"]] != list(range(1, 193)):
        raise ValueError("Unmatched exercise responses")
    return dict(key=KEY, info=dict(result["identity"], format="roles"),
                rows=[dict(row, index=i % 48) for i, row in enumerate(result["rows"])])


def packets(suites):
    """Only four sets of 48 prompts need generation. Extra tests reuse their answers."""
    parts = (("30",), ("31",), tasks.controls.initial.wording.MODES, STYLES)
    result = {}
    for name, names in zip(PACKETS, parts, strict=True):
        rows = [r for k in names for r in suites[k][0]]
        models = (BASE, *MODELS[2:]) if name == "fresh" else (BASE,)
        saved = {m: [r for k in names for r in suites[k][1][m]] for m in models}
        if len(rows) != 48 or any(len(arm) != 48 for arm in saved.values()):
            raise ValueError("Incomplete historical packet")
        result[name] = rows, saved
    return result


def split(groups, arm, model):
    if len(arm["rows"]) != 192:
        raise ValueError("Incomplete exercise responses")
    paired = {}
    for i, name in enumerate(PACKETS):
        rows, saved = groups[name]
        answers = old.validate(dict(arm, rows=arm["rows"][48*i:48*(i+1)]), KEY, model)
        if any(a["prompt_tokens"] != b["prompt_tokens"] for a, b in zip(saved[BASE], answers, strict=True)):
            raise ValueError("Different Nano tokenization")
        paired[name] = rows, {**saved, KEY: answers}
    return tasks.controls.suites(paired)


def retention():
    from model.nano38 import runtime
    return shared.retention(runtime)


def read(collect=False):
    """Seal each local phase once and resume only with identical source and checkpoint hashes."""
    worker.actions.start(RUN, PIN, collect)
    previous()
    baseline = archive.read()
    control = packets(baseline[3])
    prompts = [row["prompt"] for k in PACKETS for row in control[k][0]]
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
        return shared.baseline.once(RUN, name, generate, pin, collect)

    arm = once("generation", lambda: refs.previous.runner.invoke(sys.modules[__name__], rows, KEY))
    shared.validate(rows, arm, stamp, key=KEY)
    outcomes = {KEY: {}}
    refs.OLD.partition(outcomes, dict(groups, transfer=transfer), {KEY: arm}, [KEY])
    raw = once("retention", retention)
    shared.trial.retention_summary(dict(raw, before=raw["after"], original=raw["updated"]),
                                   {"familiar": 1792, "earlier": 384})
    exercises = split(control, once("exercises", lambda: invoke(prompts)), stamp["models"][KEY])
    if (set(pin["runs"]) != {"generation", "retention", "exercises"}
            or len(raw["lengths"]) != 331 or sum(raw["lengths"]) != 36217
            or raw["lengths"] != baseline[1]["lengths"] or identity(rows, prompts) != stamp):
        raise ValueError("Changed replay inputs or prose controls")
    if collect:
        save(PIN, pin)
    return outcomes[KEY], raw, arm["metrics"], exercises, baseline


def restore_votes(baseline, published):
    """Rebuild the inherited exercise verdicts and verify the sealed 3.7 changes."""
    previous_groups, earlier = baseline[3:]
    before = archive.restore_votes(earlier[3], earlier[4], archive.previous()[1])
    votes, evidence = archive.decisions(previous_groups, earlier[3], before, published["first"], False, published)
    if any(published[k] != v for k, v in evidence.items()):
        raise ValueError("Changed historical exercise verdicts")
    return votes


def decisions(groups, originals, votes, first, grade, expected):
    """Only an unchanged answer to the same case and tests can inherit a pass."""
    if set(groups) != set(originals) or set(groups) != set(votes) or len(groups) != 9:
        raise ValueError("Incomplete exercise checks")
    pending, checks = {}, {}
    for name, (cases, arms) in groups.items():
        rows, saved = originals[name]
        old_votes = votes[name]["decisions"][BASE]
        ids = [row["id"] for row in cases if row["suite"] == "code"]
        if (set(arms) != (set(MODELS) if name in STYLES else set(PAIR)) or cases != rows
                or any(arms[k] != saved[k] for k in arms if k != KEY)
                or votes[name]["positive_controls"] != 24 or set(votes[name]["decisions"]) != {BASE}
                or len(ids) != 24 or len(old_votes) != 24 or set(ids) != set(old_votes)
                or set(old_votes.values()) - VERDICTS):
            raise ValueError("Changed archived exercise or verdict")
        keep = {}
        for row, a, b in zip(cases, arms[BASE], arms[KEY], strict=True):
            if row["suite"] != "code":
                continue
            idx = row["id"]
            if a["answer"] == b["answer"]:
                keep[idx] = old_votes[idx]
            else:
                pending.setdefault(name, {})[idx] = (row["tests"], b["answer"])
        checks[name] = dict(positive_controls=24, decisions={KEY: keep})
    stamp = dict(first=first, candidate=KEY, pending=public.digest(pending))
    path = RUN / "exercise_verdicts.json"
    if grade and not path.exists():
        results = {}
        for name, items in pending.items():
            old.grade_code(groups[name][0], {})
            results[name] = {}
            for idx, (tests, answer) in items.items():
                code = old.admissible(answer)
                results[name][idx] = ("rejected" if code is None else
                                      "passed" if old.execute(code, tests) else "failed")
        save(path, dict(identity=stamp, votes=results))
    sha = digest(path) if grade else expected["verdicts"]
    cache = verified(path, sha)
    if cache["identity"] != stamp or set(cache["votes"]) != set(pending):
        raise ValueError("Changed exercise evidence")
    for name, results in cache["votes"].items():
        if set(results) != set(pending[name]) or set(results.values()) - VERDICTS:
            raise ValueError("Unmatched exercise verdicts")
        checks[name]["decisions"][KEY].update(results)
    changed = sum(map(len, pending.values()))
    return checks, dict(verdicts=sha, reused=216-changed, graded=changed)


def score_exercises(groups, baseline, published, first, grade, expected):
    before = restore_votes(baseline, published)
    current, proof = decisions(groups, baseline[3], before, first, grade, expected)
    # The existing scorer expects two fixed Nano labels. Only translate in memory.
    slots = dict(zip(PAIR, (tasks.BASE, tasks.KEY), strict=True))
    labels = {v: k for k, v in slots.items()}

    def project(arms, names):
        return {names.get(k, k): v for k, v in arms.items()}

    def checks(values):
        return {k: dict(v, decisions=project(v["decisions"], slots)) for k, v in values.items()}

    def restore(values):
        return {k: dict(v, counts=project(v["counts"], labels)) for k, v in values.items()}

    inputs = {k: (rows, project(arms, slots)) for k, (rows, arms) in groups.items()}
    scores, retained, status = tasks.scores(inputs, checks(current), checks(before), tasks.peers.previous()[2])
    result = dict(candidate=KEY, baseline=BASE, first=first, **proof, positive_controls=48,
                  retention_controls=168, scores=restore(scores), retention=restore(retained),
                  code_status=project(status, labels))
    for field in ("scores", "retention"):
        if set(result[field]) != set(published[field]):
            raise ValueError("Changed exercise suites")
        for name, prev in published[field].items():
            row = result[field][name]
            if (row["total"] != prev["total"] or KEY not in row["counts"]
                    or {k: v for k, v in row["counts"].items() if k != KEY}
                    != {k: v for k, v in prev["counts"].items() if k != archive.BASE}):
                raise ValueError("Changed exercise controls")
    if any(result["code_status"][k] != published["code_status"][k] for k in MODELS if k != KEY):
        raise ValueError("Changed exercise statuses")
    return result


def public_controls(suites, arms, baseline, published):
    """Restore the entire verdict chain with each preceding submission and its own grader."""
    earlier = baseline[4][0]
    controls = archive.public_controls(suites, arms, earlier, archive.previous()[0])
    items = shared.trial.submissions(suites, shared.matrix(suites, arms, earlier, baseline[0]))
    votes, proof = shared.decisions(archive.RUN / "public_verdicts.json", items, controls,
                                    published["files"], False, published)
    if any(published[k] != v for k, v in proof.items()):
        raise ValueError("Changed historical public verdicts")
    return items, votes


def response_changes(suites, control, answers):
    """Count exact text changes against 3.7 and the underlying 3.1 model on the same 143 prompts."""
    pin = verified(shared.baseline.PIN, TRUNK)
    saved = verified(shared.baseline.RUN / "generation.json", pin["runs"]["generation"])
    arm = saved["run"]
    if (saved["identity"] != pin["identity"] or arm["identity"] != pin["identity"]["model"]
            or arm["model"] != shared.baseline.KEY):
        raise ValueError("Changed language model answers")
    cases = [r for name in refs.OLD.PUBLIC for r in suites[name]]

    def flatten(groups):
        return [r for name in refs.OLD.PUBLIC for r in groups[name]]

    rows = {shared.baseline.KEY: arm["cases"][:143], BASE: flatten(control), KEY: flatten(answers)}
    if (len(cases) != 143 or set(r["suite"] for r in cases) != set(public.SUITES)
            or any([r["id"] for r in responses] != [r["id"] for r in cases] for responses in rows.values())
            or any(len({r["prompt_tokens"] for r in group}) != 1 for group in zip(*rows.values(), strict=True))):
        raise ValueError("Mismatched public prompts")

    def changes(left, right):
        delta = Counter(case["suite"] for case, a, b in zip(cases, rows[left], rows[right], strict=True)
                        if a["answer"] != b["answer"])
        return dict(total=sum(delta.values()), categories={k: delta[k] for k in public.SUITES})

    observed = changes(shared.baseline.KEY, BASE)
    if observed["total"] != 1 or observed["categories"]["ifeval"] != 1:
        raise ValueError("Different public response history")
    return {k: changes(k, KEY) for k in (shared.baseline.KEY, BASE)}


def validate(history, exercises, changes):
    """Reconcile code verdicts and public transitions before accepting a comparison."""
    for part, n in ((history, 230), (exercises, 216)):
        if (any(type(part[k]) is not int or part[k] < 0 for k in ("reused", "graded"))
                or part["reused"] + part["graded"] != n):
            raise ValueError("Unmatched verdict counts")
    if (set(exercises["code_status"]) != set(MODELS)
            or (exercises["positive_controls"], exercises["retention_controls"]) != (48, 168)):
        raise ValueError("Missing exercise controls")
    for k in MODELS:
        counts = exercises["code_status"][k]
        if (set(counts) - VERDICTS or any(type(v) is not int or v < 0 for v in counts.values())
                or sum(counts.values()) != 48
                or counts.get("passed", 0) != exercises["scores"]["code"]["counts"][k]):
            raise ValueError("Invalid exercise outcomes")
    categories = history["scores"]["categories"]
    if set(changes) != {shared.baseline.KEY, BASE} or set(categories) != set(public.SUITES):
        raise ValueError("Incomplete public comparisons")
    for k, diff in changes.items():
        if (set(diff["categories"]) != set(categories) or type(diff["total"]) is not int
                or sum(diff["categories"].values()) != diff["total"]):
            raise ValueError("Unmatched public changes")
        for name, num in diff["categories"].items():
            row = categories[name]
            changed = row["raw"]["gains"] + row["raw"]["losses"]
            if type(num) is not int or not 0 <= num <= row["total"] or k == BASE and changed > num:
                raise ValueError("Inconsistent public transitions")
    # The two frozen controls differed on exactly one IFEval prompt and no code.
    prior_delta = changes[shared.baseline.KEY]["categories"]
    current_delta = changes[BASE]["categories"]
    if any(abs(n - prior_delta[k]) > int(k == "ifeval") for k, n in current_delta.items()):
        raise ValueError("Contradictory reference deltas")
    code = sum(n for k, n in current_delta.items() if k in shared.trial.grades.nano19.CODE)
    if type(history["distinct"]) is not int or not 0 <= history["distinct"] <= history["graded"] <= code:
        raise ValueError("Unchanged code was graded again")


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if grade else json.loads(REPORT.read_text())
    paths = [PIN, archive.PIN, archive.REPORT, shared.baseline.PIN, Path(__file__),
             *(Path(m.__file__) for m in (archive, shared, tasks, replay, shared.trial, shared.baseline))]
    stamp = files(paths)
    first = digest(PIN)
    published, reference, _, _ = previous()
    answers, raw, metrics, groups, baseline = read()
    control, before = baseline[:2]
    suites, arms, _ = prior.repeat.original.read()
    changes = response_changes(suites, control, answers)
    controls = public_controls(suites, arms, baseline, published)
    exercises = score_exercises(groups, baseline, reference, first, grade,
                                None if grade else expected["exercises"])
    verdicts = RUN / "public_verdicts.json"
    result, proof = shared.compare(suites, arms, control, before, answers, raw, controls, stamp, grade,
                                   None if grade else expected["replay"], left=BASE, right=KEY, verdicts=verdicts)
    shared.verify_prior(result, published, earlier=archive.BASE, candidate=KEY)
    legacy = replay.archive.recovery(published, dict(suites, transfer=prior.transfer.cases()), answers, raw)
    history = dict(candidate=KEY, baseline=BASE, files=stamp, metrics=metrics, **proof, **result, legacy=legacy)
    validate(history, exercises, changes)
    if (previous()[:2] != (published, reference) or digest(verdicts) != proof["verdicts"]
            or digest(RUN / "exercise_verdicts.json") != exercises["verdicts"]
            or first != digest(PIN) or stamp != files(paths)):
        raise ValueError("Changed replay evidence")
    record = dict(candidate=KEY, baseline=BASE, first=first, files=stamp, replay=history,
                  exercises=exercises, response_changes=changes)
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
    history, exercises = record["replay"], record["exercises"]
    for group in (history["scores"], exercises["scores"], exercises["retention"]):
        for name, row in group.items():
            if "counts" in row:
                print(name, row["total"], row["counts"][BASE], row["counts"][KEY],
                      row["raw"]["gains"], row["raw"]["losses"])
    seq = history["retention"]
    print("Sequences", seq["total"], seq["before"], seq["after"], seq["gains"], seq["losses"])
    print("Prose", seq["prose"])
    print("Public changes", record["response_changes"])


if __name__ == "__main__":
    if sys.argv[1:] == [KEY]:
        from model.nano38 import runtime
        json.dump(worker.collect(runtime, json.load(sys.stdin), KEY), sys.stdout, allow_nan=False)
    else:
        main()
