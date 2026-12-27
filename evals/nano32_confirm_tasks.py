"""Seal Nano 3.2r responses to new instructions and replay every 3.1 exercise check."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals import nano32_tasks as initial
from evals.nano32_tasks import BASE, CAP, digest, nano, old, prepare, prior, public, public_worker, save, wording

KEY = "nano-3.2r"
MODELS = (BASE, KEY, *prior.MODELS[2:])


def candidate_id():
    from model.nano32 import conservative
    pin = conservative.verify()
    return dict(weights=pin["weights"], parent=pin["parent"], format="roles")


def generate(key, prompts):
    if (key not in MODELS or not isinstance(prompts, list) or len(prompts) != 48
            or any(type(q) is not str or not q.strip() or len(q) > 4096 for q in prompts)):
        raise ValueError("Expected a confirmation decoder and 48 unlabeled prompts")
    if key != KEY:
        return prior.generate(key, prompts)
    from model.nano32 import conservative
    planner = old.Planner("eco")
    with old.model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        info = candidate_id()
        tok, net = nano.Tokenizer(), conservative.load()
        rows = []
        for index, prompt in enumerate(prompts):
            if planner(CAP).check().max_tokens < CAP:
                raise ValueError("Insufficient output budget")
            ids = nano.prompt_ids(tok, prompt, CAP)
            text, stop, count = nano.generate_counted(mx, net, tok, ids, CAP)
            rows.append(dict(index=index, prompt_tokens=len(ids), generation_tokens=count,
                             answer=text, stopped=stop))
        if info != candidate_id():
            raise ValueError("Changed Nano 3.2r checkpoint")
        return dict(key=key, info=info, rows=rows)


if __name__ == "__main__" and sys.argv[1:2] == ["--worker"]:
    json.dump(generate(sys.argv[2], json.load(sys.stdin)), sys.stdout, allow_nan=False)
    raise SystemExit


from evals import nano32_confirm_code as code

PIN = Path(__file__).with_name("nano32_confirm_tasks_first.json")
REPORT = Path(__file__).with_suffix(".json")
RUN = prepare.RUN / "confirm_tasks"
VERDICTS = RUN / "verdicts.json"
STYLES = code.STYLES
STYLE_SLOTS = dict(zip(initial.STYLES, STYLES, strict=True))
LABELS = dict(candidate=KEY, score_key=initial.KEY, style_slots=STYLE_SLOTS)


def packet():
    original = initial.packet()
    fresh = code.held()
    if (len(fresh) != 48 or [r["style"] for r in fresh] != [s for s in STYLES for _ in range(24)]
            or any(len({r[k] for r in fresh + original}) != 96 for k in ("id", "prompt"))
            or any((a["tests"], a["expected"]) != (b["tests"], b["expected"])
                   for a, b in zip(fresh, original, strict=True))):
        raise ValueError("Changed controls or repeated instructions")
    return fresh


def identity():
    """Inherit only the prior protocol, verified inputs and peer identities, never its results."""
    from evals import nano32_confirm_blind as blind
    from model.nano32 import conservative, recovery_data
    fresh = packet()
    admission = json.loads(recovery_data.PIN.read_text())
    if (admission["sources"] != recovery_data.sources()
            or admission["held"] != public.digest((blind.rows(), fresh))):
        raise ValueError("Changed confirmation exercises after admission")
    stamp = prior.identity(prior.packet(), old.packet())
    if stamp != json.loads(prior.PIN.read_text())["identity"]:
        raise ValueError("Changed 3.1 comparison")
    models = {k: candidate_id() if k == KEY else stamp["models"][k] for k in MODELS}
    modules = (initial, code, code.original, conservative, prepare, wording, initial.extra)
    files = prepare.files([Path(__file__), *(Path(m.__file__) for m in modules), conservative.PIN,
                           recovery_data.PIN, prepare.PIN, prior.PIN, prior.REPORT,
                           wording.PIN, wording.REPORT, initial.extra.REPORT])
    return dict(stamp, **LABELS, files={**stamp["files"], **files}, models=models,
                tasks=public.digest(fresh), retention=public.digest(wording.variants()),
                exercises=[stamp["retention"], stamp["tasks"]])


def once(key, group, rows, pin, collect):
    name = key if group == "fresh" else group
    path = RUN / (name + ".json")
    prompts = [r["prompt"] for r in rows]
    inputs = dict(identity=pin["identity"], group=group, prompts=public.digest(prompts))
    info = pin["identity"]["models"][key]
    if collect:
        if not path.exists():
            print("Collecting", group, key, flush=True)
            proc = subprocess.run([sys.executable, "-IB", __file__, "--worker", key],
                                  input=json.dumps(prompts), text=True, check=True,
                                  stdout=subprocess.PIPE, timeout=2400)
            arm = json.loads(proc.stdout)
            old.validate(arm, key, info)
            save(path, dict(inputs=inputs, arm=arm))
        pin["runs"][name] = digest(path)
    saved = json.loads(public_worker.verified(path, pin["runs"][name]))
    if set(saved) != {"inputs", "arm"} or saved["inputs"] != inputs:
        raise ValueError("Changed 3.2r input packet")
    return old.validate(saved["arm"], key, info)


def read(collect=False):
    if collect:
        if PIN.exists():
            raise FileExistsError(PIN)
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    stamp = identity()
    pin = dict(identity=stamp, runs={}) if collect else json.loads(PIN.read_text())
    if pin["identity"] != stamp:
        raise ValueError("Changed 3.2r task or model fingerprint")
    (newer, recent), (older, past) = prior.read()
    variants, diagnostics = wording.read()
    prompts = [r for mode in wording.MODES for r in variants[mode]]
    groups = {}
    for name, cases, saved in (("30", older, past), ("31", newer, recent), ("wording", prompts, diagnostics)):
        groups[name] = (cases, {BASE: saved[BASE], KEY: once(KEY, name, cases, pin, collect)})
    fresh = packet()
    groups["fresh"] = (fresh, {k: once(k, "fresh", fresh, pin, collect) for k in MODELS})
    if (set(pin["runs"]) != {*MODELS, "30", "31", "wording"} or stamp != identity()
            or any(a["prompt_tokens"] != b["prompt_tokens"] for _, arms in groups.values()
                   for a, b in zip(arms[BASE], arms[KEY], strict=True))):
        raise ValueError("Unmatched confirmation comparison")
    if collect:
        save(PIN, pin)
    return groups


def suites(groups):
    """Use the frozen splitter and extra probes. Preserve actual style names for grading."""
    rows, arms = groups["fresh"]
    if [r["style"] for r in rows] != [s for s in STYLES for _ in range(24)]:
        raise ValueError("Unexpected confirmation styles")
    slots = [dict(r, style=initial.STYLES[i//24]) for i, r in enumerate(rows)]
    result = initial.suites(dict(groups, fresh=(slots, arms)))
    for i, (slot, style) in enumerate(STYLE_SLOTS.items()):
        _, answers = result.pop(slot)
        result[style] = rows[24*i:24*(i+1)], answers
    return result


def scores(packets, votes, previous):
    """Translate only the in-memory scoring keys required by the original summary."""
    if set(packets) != set(votes):
        raise ValueError("Missing 3.2r checks")

    def columns(mapping):
        if KEY not in mapping or initial.KEY in mapping:
            raise ValueError("Wrong confirmation decoder")
        return {initial.KEY if k == KEY else k: v for k, v in mapping.items()}

    slots = {style: slot for slot, style in STYLE_SLOTS.items()}
    groups, checks = {}, {}
    for name, (rows, arms) in packets.items():
        field = slots.get(name, name)
        groups[field] = rows, columns(arms)
        checks[field] = dict(votes[name], decisions=columns(votes[name]["decisions"]))
    fresh, retention = initial.scores(groups, checks, previous)
    status = {k: dict(Counter(v for s in STYLES for v in votes[s]["decisions"][k].values()))
              for k in MODELS}
    return fresh, retention, columns(status)


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    seal = digest(PIN)
    packets = suites(read())
    previous = initial.historical_votes()
    if digest(PIN) != seal:
        raise ValueError("Changed first responses")
    if grade and not VERDICTS.exists():
        checks = {}
        for name, (cases, arms) in packets.items():
            print("Checking", KEY, name, flush=True)
            checks[name] = old.grade_code(cases, arms if name in STYLES else {KEY: arms[KEY]})
        save(VERDICTS, dict(first=seal, checks=checks))
    sha = digest(VERDICTS) if grade else json.loads(REPORT.read_text())["verdicts"]
    evidence = json.loads(public_worker.verified(VERDICTS, sha))
    if (evidence["first"] != seal or digest(PIN) != seal
            or identity() != json.loads(PIN.read_text())["identity"]):
        raise ValueError("Changed confirmation responses or controls")
    fresh, retention, status = scores(packets, evidence["checks"], previous)
    record = dict(**LABELS, first=seal, verdicts=sha, positive_controls=48,
                  retention_controls=24*len(previous), scores=fresh, retention=retention, code_status=status)
    if grade:
        save(REPORT, record)
    if json.loads(REPORT.read_text()) != record:
        raise ValueError("Different 3.2r exercise recount")
    for group in ("scores", "retention"):
        for name, row in record[group].items():
            counts = {KEY if k == initial.KEY else k: v for k, v in row["counts"].items()}
            print(group, STYLE_SLOTS.get(name, name), "of", row["total"], counts,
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
