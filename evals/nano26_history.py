"""Replay every integrated proposal against Nano 2.5, including rejected proposals."""
from collections import Counter
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals import nano26_worker as worker
from evals.nano26_worker import BASE, KEY, nano


def cap(case):
    return 160 if str(case["id"]).startswith("rephrased-") else worker.CAP


def proposals(tasks, policy):
    tok = nano.Tokenizer()
    for index, item in enumerate(tasks):
        limit = cap(item)
        ids = nano.prompt_ids(tok, item["prompt"], limit)
        choice = policy.propose(tok.decode(ids[2:-1]))
        if choice is not None:
            yield index, tok, ids, limit, choice


def run(requests):
    """The pinned 2.6 worker omits rejected proposals. Keep them here for coverage."""
    if any(set(item) != {"id", "prompt"} for item in requests):
        raise ValueError("Expected only IDs and prompts")
    from model.nano26 import runtime
    planner = worker.Planner("eco")
    rows = []
    with worker.model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        planner.before_load()
        parent = worker.prior.load()
        policy = runtime.load(parent=parent)
        for i, tok, ids, limit, choice in proposals(requests, policy):
            if len(rows) % 32 == 0:
                planner.before_load()
            if planner(limit).check().max_tokens < limit:
                raise ValueError("Insufficient history budget")
            before = parent.generate(mx, tok, ids, limit)
            after = policy.apply(tok, before, choice, limit)
            rows.append(dict(index=i, id=requests[i]["id"], prompt_tokens=len(ids),
                             before=worker.completion(*before), after=worker.completion(*after)))
            if len(rows) % 100 == 0:
                print("History proposals", len(rows), "through", i + 1, file=sys.stderr, flush=True)
    return rows


if __name__ == "__main__":
    if sys.argv[1:] != ["history"]:
        raise SystemExit("Expected history")
    json.dump(run(json.load(sys.stdin)), sys.stdout)
    raise SystemExit

# No task keys, prior grades or saved answers are imported by the worker.
from evals import nano18_controls as runner, nano24_grades as grades, nano25 as trial
from evals import nano25_check as check, nano25_collect as previous, nano25_decision as decision
from evals import nano25_format as corrected, public, public_worker
from evals.nano12_controls import save
from model.nano11.sources import digest

FOLLOWUP = {"reader-confirm": check, "format": corrected}
FRESH = (*grades.FRESH, "confirmation", *previous.FRESH, *FOLLOWUP)
PRIOR = trial.retention.prior


def path():
    from evals.nano26_controls import CACHE
    return CACHE / "history.json"


def inputs():
    groups = previous.inputs()
    if public.digest(groups) != json.loads(previous.PINS.read_text())["identity"]["groups"]:
        raise ValueError("Changed 2.5 history")
    groups.update({"reader-confirm": check.packet.cases(), "format": corrected.corrected()})
    for name, source in FOLLOWUP.items():
        if public.digest(groups[name]) != json.loads(source.PINS.read_text())["identity"]["tasks"]:
            raise ValueError("Changed 2.5 follow-up")
    if (sum(map(len, groups.values())) != 6029 or
            any(len({c["id"] for c in cases}) != len(cases) for cases in groups.values())):
        raise ValueError("Incomplete or duplicate history")
    return groups


def packet(groups):
    # Original and format-corrected cases share IDs. Bind both order and group.
    return [(name, c) for name, cases in groups.items() for c in cases]


def collect(identity):
    target = path()
    if target.exists():
        raise FileExistsError(target)
    tasks = packet(inputs())
    rows = runner.invoke(sys.modules[__name__], [c for _, c in tasks], "history")
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    save(target, dict(identity=identity, packet=public.digest(tasks), proposals=rows))
    return target


def replay(tasks, rows, policy):
    changes = []
    expected = proposals([c for _, c in tasks], policy)
    for (i, tok, ids, limit, choice), row in zip(expected, rows, strict=True):
        name, c = tasks[i]
        if (set(row) != {"index", "id", "prompt_tokens", "before", "after"}
                or type(row["index"]) is not int or row["index"] != i or row["id"] != c["id"]
                or type(row["prompt_tokens"]) is not int or row["prompt_tokens"] != len(ids)):
            raise ValueError("Missing or misaligned proposal")
        before, after = row["before"], row["after"]
        for reply in (before, after):
            n = reply["generation_tokens"]
            if (set(reply) != trial.old.FIELDS or not isinstance(reply["answer"], str)
                    or not isinstance(reply["route"], str) or not reply["route"]
                    or type(n) is not int or not 1 <= n <= limit
                    or reply["finish_reason"] not in ("stop", "length")
                    or reply["finish_reason"] == "length" and n != limit):
                raise ValueError("Invalid prior response or token budget")
        draft = (before["answer"], before["finish_reason"] == "stop",
                 before["generation_tokens"], before["route"])
        if worker.completion(*policy.apply(tok, draft, choice, limit)) != after:
            raise ValueError("Non-reproducible proposal")
        if before != after:
            cost = before["generation_tokens"] + len(tok.encode(after["answer"])) + 1
            if after["finish_reason"] != "stop" or after["generation_tokens"] != cost:
                raise ValueError("Incorrect cumulative output budget")
            changes.append((name, c, row))
    return changes


def prior_answers(groups, attempts):
    """Reconstruct archived replies where available. Older extra cases kept only edits."""
    if not attempts:
        return {}
    pins = json.loads(previous.PINS.read_text())
    actions = json.loads(public_worker.verified(previous.FIRST, pins["first"]))["actions"]
    earlier = previous.history()
    needed = {name for name, _, _ in attempts}
    base = {}
    if needed.intersection(grades.SIZES):
        parents = grades.baselines({k: groups[k] for k in grades.SIZES})
        base.update({name: arms[0]["cases"] for name, arms in parents.items()})
    if needed.intersection(previous.FRESH):
        controls = previous.controls.read()[trial.KEEP]["cases"]
        for i, name in enumerate(previous.FRESH):
            base[name] = controls[40*i:40*(i+1)]
    for name in needed.intersection(FOLLOWUP):
        stamp = json.loads(FOLLOWUP[name].PINS.read_text())
        source = previous.controls.CACHE / (name + "-models.json")
        record = json.loads(public_worker.verified(source, stamp["runs"]["models"]))
        if record["identity"] != stamp["identity"]:
            raise ValueError("Changed reader controls")
        base[name] = record["run"][BASE]["cases"]
    result = {}
    for name in needed:
        for i, c in enumerate(groups[name]):
            old = earlier[name][i] if name in earlier else {}
            action = actions[name][i] if name in actions else {}
            selected = action if "after" in action else old
            if "after" in selected:
                # The old edit records count draft and replacement tokens separately.
                reply = dict(selected["after"], id=selected["id"])
                reply["generation_tokens"] += selected["before"]["generation_tokens"]
            elif name == "confirmation":
                reply = dict(old["before"], id=old["id"])
            elif name == "extra":
                continue
            else:
                reply = base[name][i]
            if reply["id"] != c["id"]:
                raise ValueError("Different archived case")
            result[name, c["id"]] = reply
    for name, c, row in attempts:
        reply = result.get((name, c["id"]))
        if reply:
            # 2.2 named the learned program path "phrases" in its original archive.
            expected = {k: reply[k] for k in trial.old.FIELDS}
            if expected["route"] == "phrases":
                expected["route"] = "program"
            if expected != row["before"]:
                raise ValueError("Prior answer did not reproduce")
        if "previous" in c and row["before"]["answer"] != c["previous"]:
            raise ValueError("Changed prior blind answer")
    return result


def is_code(c):
    return c.get("suite") in grades.previous.CODE or c.get("kind") == "program"


def grade_one(name, c, reply, probes):
    if name == "extra":
        return PRIOR.grade(c, reply, probes)
    if name == "dev-program":
        return reply["finish_reason"] == "stop" and grades.pilot.executed(
            reply["answer"], c["expected"], c["probes"])
    if is_code(c):
        grader = (grades.unseen22 if name in FRESH else grades.previous.PAIRED[name]
                  if name in grades.previous.PAIRED else grades.holdout18_code if name == "code"
                  else public.SUITES[c["suite"]])
        return grader.grade(c, reply["answer"])
    scorer = grades.fresh_score if name in FRESH else grades.previous.score
    return scorer(name, [c], KEY, [reply], {})["cases"][0]["passed"]


def prior_code(name, c, reply):
    """The two recent broad controls have separate, already frozen code verdicts."""
    if name in grades.FRESH:
        source, model = grades.VERDICTS, grades.BASE
        sha = json.loads(grades.GRADES.read_text())["sha256"]
        votes = json.loads(public_worker.verified(source, sha))
    elif name in previous.FRESH:
        model = trial.KEEP
        sha = json.loads(trial.REPORT.read_text())["verdicts"]
        votes = json.loads(public_worker.verified(trial.VERDICTS, sha))["code"]
    else:
        return reply.get("passed")
    return votes[grades.nano19.sandbox_key(name, model, c, reply)]


def code_grades(changes, archived, sha, grade, code_sha):
    entries = [(name, c, r) for name, c, r in changes if is_code(c)]
    if not entries and code_sha is None:
        return {}, None
    target = path().with_name("history-code.json")
    if grade:
        if code_sha is not None or target.exists():
            raise FileExistsError(target)
        probes = {}
        if any(c.get("group") == "previous_dev" for _, c, _ in entries):
            probes = PRIOR.nano21_language.development(PRIOR.pilot.parent_data()["dev"])
        votes = {}
        for name, c, row in entries:
            before = prior_code(name, c, archived.get((name, c["id"]), {}))
            if before is None:
                before = grade_one(name, c, row["before"], probes)
            after = grade_one(name, c, row["after"], probes)
            if type(before) is not bool or type(after) is not bool:
                raise ValueError("Missing historical code verdict")
            votes[public.digest([name, c, row])] = [before, after]
        save(target, dict(history=sha, votes=votes))
        code_sha = digest(target)
    record = json.loads(public_worker.verified(target, code_sha))
    if (record["history"] != sha or not entries
            or set(record["votes"]) != {public.digest(r) for r in entries}):
        raise ValueError("Different historical code submissions")
    return record["votes"], code_sha


def summarize(tasks, changes, history, votes):
    def group(name, c):
        return c["group"] if name == "extra" else name

    sizes = Counter(group(name, c) for name, c in tasks)
    groups = {name: dict(total=n, rerouted=0, gains=0, losses=0, pending=0) for name, n in sizes.items()}
    inherited = history["lost_ids"]
    known = {(group(name, c), c["id"]) for name, c in tasks}
    if (history["pending"] or len({tuple(r) for r in inherited}) != history["losses"]
            or len(inherited) != history["losses"] or any(tuple(r) not in known for r in inherited)):
        raise ValueError("Unverified prior losses")
    suites = {k: dict(history["suites"][k]) for k in (BASE, trial.QWEN)}
    suites[KEY] = suites[BASE].copy()
    lost, pending, repaired = [], [], []
    for name, c, row in changes:
        label = group(name, c)
        key = [label, c["id"]]
        summary = groups[label]
        summary["rerouted"] += 1
        if "previous" in c:
            if row["before"]["answer"] != row["after"]["answer"]:
                pending.append(key)
                summary["pending"] += 1
            continue
        if is_code(c):
            before, after = votes.pop(public.digest([name, c, row]))
        else:
            before, after = (grade_one(name, c, row[arm], {}) for arm in ("before", "after"))
        if type(before) is not bool or type(after) is not bool or key in inherited and before:
            raise ValueError("Invalid or inconsistent historical verdict")
        if name in trial.old.PUBLIC:
            suites[KEY][c["suite"]] += int(after) - int(before)
        if before and not after:
            lost.append(key)
            summary["losses"] += 1
        if after and not before:
            summary["gains"] += 1
            if key in inherited:
                repaired.append(key)
    if votes:
        raise ValueError("Unused code verdict")
    totals = {k: sum(g[k] for g in groups.values()) for k in ("total", "rerouted", "gains", "losses", "pending")}
    return dict(**totals, lost_ids=lost, pending_ids=pending, groups=groups, suites=suites,
                public={k: sum(v.values()) for k, v in suites.items()},
                inherited_lost_ids=inherited, repaired_ids=repaired)


def recount(identity, expected_sha, *, grade=False, code_sha=None):
    record = json.loads(public_worker.verified(path(), expected_sha))
    if record["identity"] != identity:
        raise ValueError("Changed replay identity")
    groups = inputs()
    tasks = packet(groups)
    if record["packet"] != public.digest(tasks):
        raise ValueError("Changed replay tasks")
    from model.nano26 import runtime
    pin = runtime.verify()
    policy = runtime.Decoder(None, json.loads(runtime.PARAMS.read_text()))
    changes = replay(tasks, record["proposals"], policy)
    files = json.loads(decision.PIN.read_text())["files"]
    report = json.loads(public_worker.verified(trial.REPORT, files[trial.REPORT.name]))
    if report["first"] != digest(previous.PINS) or report["history"]["total"] != 5869:
        raise ValueError("Different prior results")
    attempts = [(*tasks[row["index"]], row) for row in record["proposals"]]
    archived = prior_answers(groups, attempts)
    votes, code_sha = code_grades(changes, archived, expected_sha, grade, code_sha)
    result = summarize(tasks, changes, report["history"], votes)
    if digest(path()) != expected_sha or runtime.verify() != pin:
        raise ValueError("Changed model or decisions during recount")
    return dict(**result, proposals=len(record["proposals"]), code_sha=code_sha)
