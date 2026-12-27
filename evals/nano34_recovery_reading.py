"""Replay the exact 3.4 study with one prospectively frozen recovery checkpoint."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals import nano34_reading as original
from evals.nano34_reading import (BASE, HISTORY, STYLES, digest, historical_rows, public, public_worker,
                                  reader, save, study, worker)

KEY = "nano-3.4r"
MODELS = (KEY, BASE, *worker.PEERS)
FIRST = Path(__file__).with_name("nano34_recovery_reading_first.json")
REPORT = Path(__file__).with_suffix(".json")
RUN = original.RUN.parent / "recovery_reading"
SLOTS = {KEY: original.SLOTS[original.KEY], BASE: original.SLOTS[BASE]}


def slots(values):
    """Translate comparison columns for the frozen 3.3 report validators only."""
    return {SLOTS.get(k, k): v for k, v in values.items()}


def generate(rows):
    """The worker sees only prompts and unlabeled comparison words."""
    reader.check(original.KEY, rows)
    from model.nano34 import recovery
    planner = worker.Planner("eco")
    with worker.model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        pin = recovery.verify()
        net, tok, cap = recovery.load(), worker.nano.Tokenizer(), worker.CAP

        def forward(x):
            return net(x)[0]

        answers = []
        for i, row in enumerate(rows, 1):
            if planner(cap).check().max_tokens < cap:
                raise ValueError("Incomplete generation budget")
            prompt = worker.nano.prompt_ids(tok, row["prompt"], cap)
            answer, stopped, count = worker.nano.generate_counted(mx, net, tok, prompt, cap)
            out = dict(index=i, answer=answer, stopped=stopped, generation_tokens=count)
            if "choices" in row:
                control = worker.nano.prompt_ids(tok, row["control"], cap)
                for label, prefix in (("original", ""), ("spaced", " ")):
                    tokens = [tok.encode(prefix + word) for word in row["choices"]]
                    scores, ranks = worker.likelihood(mx, forward, prompt, tokens)
                    without, _ = worker.likelihood(mx, forward, control, tokens)
                    out[label] = dict(scores=scores, rank=ranks, control=without, lengths=list(map(len, tokens)))
            answers.append(out)
            if i % 40 == 0:
                print(KEY, i, "of", len(rows), file=sys.stderr, flush=True)
        if pin != recovery.verify():
            raise ValueError("Changed reading checkpoint")
        return dict(model=KEY, identity={k: pin[k] for k in ("weights", "parent")}, rows=answers)


def inputs():
    from model.nano34 import prepare, recovery
    fresh, groups, prompts, initial, old = original.inputs()
    source = dict(first=digest(original.FIRST), report=digest(original.REPORT))
    first = json.loads(public_worker.verified(original.FIRST, source["first"]))
    report = json.loads(public_worker.verified(original.REPORT, source["report"]))
    if (report["first"] != source["first"] or first["identity"] != initial
            or first != {field:report[field] for field in ("identity", "runs", "models")}
            or set(first["models"]) != set(original.MODELS) or set(first["runs"]) != set(original.MODELS)
            or first["models"][BASE] != initial["base"] or initial["candidate"] != original.KEY
            or first["models"][original.KEY] != {k:initial[k] for k in ("weights", "parent")}
            or any(first["models"][k] != initial["peers"][k] for k in worker.PEERS)):
        raise ValueError("Mismatched initial reading seal")
    pin = recovery.verify()
    if pin["parent"] != initial["base"]["weights"]:
        raise ValueError("Different recovery parent")
    paths = [Path(__file__), Path(original.__file__), Path(reader.__file__), Path(recovery.__file__),
             recovery.PIN, original.FIRST, original.REPORT]
    stamp = dict(initial, candidate=KEY, weights=pin["weights"], parent=pin["parent"], source=source,
                 files={**initial["files"], **prepare.files(paths)})
    return fresh, groups, prompts, stamp, old


def validate(arm, size, stamp):
    if stamp["candidate"] != KEY or arm["model"] != KEY:
        raise ValueError("Wrong recovery checkpoint")
    original.validate(original.KEY, dict(arm, model=original.KEY), size, dict(stamp, candidate=original.KEY))


def collect_arm(key, rows, prompts, stamp, first):
    """Read the original sealed controls. Only the new candidate may ever be generated."""
    if key not in MODELS:
        raise ValueError("Unknown recovery arm")
    if key != KEY:
        previous = json.loads(public_worker.verified(original.FIRST, stamp["source"]["first"]))
        sha, arm = original.collect_arm(key, rows, prompts, previous["identity"], previous)
        if (arm["identity"] != previous["models"][key] or sha != previous["runs"][key]
                or (first is not None and first["runs"][key] != sha)):
            raise ValueError("Changed archived control")
        return sha, arm
    packet = study.unlabeled(rows) + [dict(prompt=q) for q in prompts]
    reader.check(original.KEY, packet)
    identity = dict(stamp=stamp, model=key, inputs=public.digest(packet))
    path = RUN / (key + ".json")
    if first is None and not path.exists():
        print("Collecting", key, len(packet), flush=True)
        proc = subprocess.run([sys.executable, "-IB", __file__, "--worker"], check=True,
                              input=json.dumps(packet), text=True, stdout=subprocess.PIPE, timeout=2400)
        arm = json.loads(proc.stdout)
        validate(arm, len(packet), stamp)
        save(path, dict(identity=identity, arm=arm))
    sha = digest(path) if first is None else first["runs"][key]
    record = json.loads(public_worker.verified(path, sha))
    if record["identity"] != identity:
        raise ValueError("Changed recovery prompts")
    validate(record["arm"], len(packet), stamp)
    return sha, record["arm"]


def reconcile(fresh, groups, arms, old, past):
    if set(arms) != set(MODELS):
        raise ValueError("Incomplete recovery comparison")
    # Project only in memory. The original scorer handles alternate boundaries, crossover
    # correlations and historical answer checks. All saved arms use real model names.
    projected = {original.KEY if k == KEY else k: v for k, v in arms.items()}
    scored = original.reconcile(fresh, groups, projected, old, past)

    def restore(value):
        if not isinstance(value, dict):
            return value
        return {KEY if k == original.KEY else k: restore(v) for k, v in value.items()}

    return restore(scored)


def run(collect=False):
    if collect:
        if REPORT.exists() or (FIRST.exists() and not (RUN / (KEY+".json")).exists()):
            raise FileExistsError("Existing reading seal")
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    fresh, groups, prompts, stamp, old = inputs()
    expected = None if collect else json.loads(REPORT.read_text())
    if collect:
        first = json.loads(FIRST.read_text()) if FIRST.exists() else None
    else:
        first = json.loads(public_worker.verified(FIRST, expected["first"]))
    if first is not None and (first["identity"] != stamp or set(first["runs"]) != set(MODELS)
                              or set(first["models"]) != set(MODELS)):
        raise ValueError("Changed recovery first responses")
    history = historical_rows(groups)
    _, past = original.archive.collect_arm(BASE, history, prompts, old["identity"], old)
    runs, models, arms = {}, {}, {}
    for key in (BASE, *worker.PEERS, KEY):
        rows = fresh + history if key == KEY else fresh
        runs[key], arm = collect_arm(key, rows, prompts if key == KEY else [], stamp, first)
        models[key], arms[key] = arm["identity"], arm["rows"]
    seal = dict(identity=stamp, runs=runs, models=models)
    if first is None:
        save(FIRST, seal)
    if json.loads(FIRST.read_text()) != seal:
        raise ValueError("Changed recovery seal")
    result = dict(**seal, first=digest(FIRST), **reconcile(fresh, groups, arms, old, past["rows"]))
    if inputs()[3] != stamp or digest(FIRST) != result["first"]:
        raise ValueError("Changed scoring inputs")
    if collect:
        save(REPORT, result)
        expected = json.loads(REPORT.read_text())
    if expected != result:
        raise ValueError("Changed recovery scores")
    print("Verified", KEY, "reading", digest(REPORT))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--collect", action="store_true")
    action.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        json.dump(generate(json.load(sys.stdin)), sys.stdout, allow_nan=False)
    else:
        run(args.collect)
