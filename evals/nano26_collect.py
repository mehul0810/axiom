"""Seal prompt-only first responses and separate raw retention evidence before grading."""
import json
from pathlib import Path

from axiom_resources import Planner, model_session
from evals import nano19, nano24_raw as public_set, nano25_raw as old, nano25_decision
from evals import nano26_controls as controls, nano26_worker as worker
from evals import nano26_history as history, nano26_grades as grades, public, public_worker
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano26 import runtime, prepare, train, pilot

PINS = Path(__file__).with_name("nano26_first.json")
CACHE = controls.CACHE
QWEN = controls.QWEN
PUBLIC = tuple(public_set.SIZES)


def groups():
    return {**public_set.packets(), **controls.packets()}


def qwen(cases_by_group):
    """Use the same archived public responses as 2.5. No new draw or rescoring here."""
    result = {}
    for name in PUBLIC:
        cases = cases_by_group[name]
        models = (nano19.trial.previous(name, cases) if name == "expanded"
                  else nano19.historical.read(name, cases))
        arm, = [a for a in models if a["model"] == QWEN]
        if (arm["provenance"]["precision"] != "4bit"
                or arm["provenance"]["revision"] != controls.runner.pinned_snapshot(QWEN)[0]):
            raise ValueError("Qwen reference changed")
        result[name] = arm["cases"]
    return result


def raw_rows():
    rows = old.retention.raw.retention_rows(worker.nano.Tokenizer())
    pins = json.loads(old.PINS.read_text())
    if public.digest(rows) != pins["identity"]["raw"] or sum(map(len, rows.values())) != 2176:
        raise ValueError("Raw regression corpus changed")
    return rows


def identity(tasks, reference):
    runtime.verify()
    modules = (controls, worker, grades, history, controls.runner, old, old.retention,
               old.retention.raw, grades.nano23_grades, grades.nano24_grades, grades.gate,
               grades.holdout18, grades.holdout18_code, grades.unseen22, nano19,
               public, public_worker, public_set, nano19.trial, nano19.historical,
               history.PRIOR, history.grades.pilot, *history.grades.previous.PAIRED.values())
    paths = [Path(m.__file__) for m in (*modules, *public.SUITES.values())]
    paths.extend(prepare.ROOT / name for name in (
        "src/axiom/tools/checks.py", "evals/nano21_worker.py", "evals/nano20_language.py",
        "model/nano15/protection.py", "model/nano21/apple.py", "model/nano/__main__.py"))
    paths.extend([Path(__file__), PINS.with_name("nano26.py"), PINS.with_name("unseen19.py"),
                  controls.PINS, runtime.PIN, old.PINS, old.REPORT, nano25_decision.PIN,
                  history.check.PINS, history.corrected.PINS, history.previous.PINS,
                  history.trial.REPORT])
    public_groups = {k: tasks[k] for k in PUBLIC}
    if public.digest(public_groups) != json.loads(old.PINS.read_text())["identity"]["public"]:
        raise ValueError("Changed public packet")
    return dict(tasks=public.digest(tasks), public_reference=public.digest(reference),
                files=prepare.files(paths))


def measure():
    rows = raw_rows()
    planner = Planner("eco")
    hits = {}
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        for name in (worker.PARENT, worker.RAW):
            planner.before_load()
            net = (worker.apple.language(train.START, worker.retained.verify(raw=True)["weights"])
                   if name == worker.PARENT else runtime.load(raw=True))
            hits[name] = {k: sorted(old.retention.raw.measure(mx, net, v, planner))
                          for k, v in rows.items()}
            del net
    return hits


def retention(hits):
    pins = json.loads(old.PINS.read_text())
    before = json.loads(public_worker.verified(old.HITS, pins["hits"]))
    if (before["identity"] != pins["identity"] or hits[worker.PARENT] != before["hits"]["parent"]
            or set(hits) != {worker.PARENT, worker.RAW}):
        raise ValueError("Did not reproduce retained successes")
    after = hits[worker.RAW]
    def delta(original):
        rows = {}
        for group, total in old.retention.raw.TOTALS.items():
            prior, now = set(original[group]), set(after[group])
            rows[group] = dict(total=total, before=len(prior), after=len(now),
                               gains=len(now-prior), losses=len(prior-now), lost_ids=sorted(prior-now))
        return dict(groups=rows, **{k: sum(g[k] for g in rows.values())
                                   for k in ("total", "before", "after", "gains", "losses")})
    old.retention.raw_results(dict(before=hits[worker.PARENT], after=after))
    return {k: delta(before["hits"][name]) for k, name in
            ((worker.PARENT, "parent"), (worker.OLD, "selected"))}


def partition(arms, groups, records, expected):
    if set(records) != set(expected):
        raise ValueError("Wrong arms")
    for name, model in records.items():
        if name != model["model"]:
            raise ValueError("Changed model")
        start = 0
        for key, rows in groups.items():
            stop = start + len(rows)
            if key in arms[name]:
                raise ValueError("Attempted to replace a response")
            arms[name][key] = model["cases"][start:stop]
            start = stop
        if start != len(model["cases"]):
            raise ValueError("Different response count")


def replay(tasks, arms, policy):
    """Verify each 2.6 action against the independently collected 2.5 answer."""
    tok = worker.nano.Tokenizer()
    for name, cases in tasks.items():
        for case, draft, actual in zip(cases, arms[worker.BASE][name], arms[worker.KEY][name], strict=True):
            ids = worker.nano.prompt_ids(tok, case["prompt"], worker.CAP)
            before = (draft["answer"], draft["finish_reason"] == "stop",
                      draft["generation_tokens"], draft["route"])
            proposal = policy.propose(tok.decode(ids[2:-1]))
            after = policy.apply(tok, before, proposal, worker.CAP)
            expected = dict(id=case["id"], prompt_tokens=len(ids), **worker.completion(*after))
            if actual != expected or (after != before and after[2] != before[2] + len(tok.encode(after[0])) + 1):
                raise ValueError("Integrated generation disagrees with replay or output budget")


def read(collect=False):
    if collect and PINS.exists():
        raise FileExistsError(PINS)
    tasks = groups()
    reference = qwen(tasks)
    stamp = identity(tasks, reference)
    pins = dict(identity=stamp) if collect else json.loads(PINS.read_text())
    if stamp != pins["identity"]:
        raise ValueError("Changed models, tasks or scoring protocol")
    arms = {name: {} for name in grades.MODELS}
    arms[QWEN].update(reference)
    partition(arms, {k: tasks[k] for k in grades.FRESH}, controls.read(),
              [worker.BASE, worker.OLD, worker.PARENT, QWEN])
    def once(name, fn):
        path = CACHE / (name + ".json")
        if collect:
            if not path.exists():
                print("Collecting", name, flush=True)
                save(path, dict(identity=stamp, run=fn()))
            pins[name] = digest(path)
        record = json.loads(public_worker.verified(path, pins[name]))
        if record["identity"] != stamp:
            raise ValueError("Changed first response inputs")
        return record["run"]

    if collect:
        train.read()
        pilot.read()
        pilot.inputs()
    for name, packet, expected in (
            ("controls", {k: tasks[k] for k in PUBLIC}, (worker.BASE, worker.OLD, worker.PARENT)),
            ("candidate", tasks, (worker.KEY, worker.RAW))):
        requests = [r for cases in packet.values() for r in cases]
        results = once("public" if name == "controls" else name,
                       lambda: controls.runner.invoke(worker, requests, name))
        partition(arms, packet, results, expected)
    grades.submissions(tasks, arms)
    replay(tasks, arms, runtime.Decoder(None, json.loads(runtime.PARAMS.read_text())))
    raw = retention(once("retention", measure))
    if collect:
        if not history.path().exists():
            print("Collecting integrated history", flush=True)
            history.collect(stamp)
        pins["history"] = digest(history.path())
    record = json.loads(public_worker.verified(history.path(), pins["history"]))
    if record["identity"] != stamp or identity(tasks, reference) != stamp:
        raise ValueError("Grading inputs changed")
    if collect:
        save(PINS, pins)
    return tasks, arms, raw, pins


if __name__ == "__main__":
    read(collect=True)
    print("First answers sealed", digest(PINS))
