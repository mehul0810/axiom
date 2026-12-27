"""Replay observed Python and arithmetic controls. Only --grade executes submissions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals import nano32_confirm_tasks as archive
from evals.nano32_confirm_tasks import CAP, STYLES, digest, initial, nano, old, public, public_worker, save
from model.nano.data import BASE as STORAGE
from model.nano26.prepare import files

BASE, KEY = archive.KEY, "nano-3.3"
MODELS = (BASE, KEY, *archive.MODELS[2:])
PACKETS = ("30", "31", "wording", "fresh")
PIN = Path(__file__).with_name("nano33_tasks_first.json")
REPORT = Path(__file__).with_suffix(".json")
RUN = STORAGE / "experiment33" / "tasks"
VERDICTS = RUN / "verdicts.json"
ARCHIVE_SHA = "c1707ebdf5bbacfb73b9d620c1f1549b76abb767630a481b6edd56d0e464afd7"


def candidate_id():
    from model.nano33 import runtime
    pin = runtime.verify()
    return dict(weights=pin["weights"], parent=pin["parent"], format="roles")


def generate(key, prompts):
    """Load one decoder for all four equal-sized groups. Each generation starts with an empty cache."""
    if (key != KEY or not isinstance(prompts, list) or len(prompts) != 48 * len(PACKETS)
            or any(type(q) is not str or not q.strip() or len(q) > 4096 for q in prompts)):
        raise ValueError("Expected Nano 3.3 and 192 unlabeled prompts")
    from model.nano33 import runtime
    planner = old.Planner("eco")
    with old.model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        info = candidate_id()
        tok, net = nano.Tokenizer(), runtime.load()
        rows = []
        for index, prompt in enumerate(prompts):
            if planner(CAP).check().max_tokens < CAP:
                raise ValueError("Insufficient generation budget")
            ids = nano.prompt_ids(tok, prompt, CAP)
            answer, stop, count = nano.generate_counted(mx, net, tok, ids, CAP)
            rows.append(dict(index=index % 48, prompt_tokens=len(ids), generation_tokens=count,
                             answer=answer, stopped=stop))
        if candidate_id() != info:
            raise ValueError("Changed Nano 3.3 model")
        return dict(key=key, info=info, rows=rows)


def previous():
    report = json.loads(public_worker.verified(archive.REPORT, ARCHIVE_SHA))
    pin = json.loads(public_worker.verified(archive.PIN, report["first"]))
    votes = json.loads(public_worker.verified(archive.VERDICTS, report["verdicts"]))
    if (votes["first"] != report["first"] or archive.identity() != pin["identity"]
            or any(report[k] != value for k, value in archive.LABELS.items())
            or (report["positive_controls"], report["retention_controls"]) != (48, 168)):
        raise ValueError("Changed 3.2r controls or first responses")
    return report, pin["identity"], votes["checks"]


def identity():
    from model.nano33 import prepare, runtime
    _, control, _ = previous()
    models = {k: candidate_id() if k == KEY else control["models"][k] for k in MODELS}
    paths = [Path(__file__), Path(runtime.__file__), runtime.PIN, prepare.PIN, prepare.PLAN,
             Path(archive.__file__), archive.PIN, archive.REPORT]
    return dict(candidate=KEY, baseline=BASE, models=models, files=files(paths), cap=CAP,
                context=old.CONTEXT, decoding="greedy", styles=list(STYLES))


def read(collect=False):
    if collect:
        if PIN.exists():
            raise FileExistsError(PIN)
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    control = archive.read()
    if set(control) != set(PACKETS) or any(len(rows) != 48 for rows, _ in control.values()):
        raise ValueError("Incomplete 3.2r exercise packet")
    prompts = [row["prompt"] for name in PACKETS for row in control[name][0]]
    stamp = dict(identity=identity(), prompts=public.digest(prompts))
    path = RUN / "answers.json"
    new = collect and not path.exists()
    if new:
        print("Collecting", KEY, len(prompts), flush=True)
        proc = subprocess.run([sys.executable, "-IB", __file__, "--worker", KEY],
                              input=json.dumps(prompts), text=True, check=True,
                              stdout=subprocess.PIPE, timeout=2400)
        data = dict(inputs=stamp, arm=json.loads(proc.stdout))
    else:
        pin = dict(**stamp, answers=digest(path)) if collect else json.loads(PIN.read_text())
        if pin != dict(**stamp, answers=pin["answers"]):
            raise ValueError("Changed first response inputs")
        data = json.loads(public_worker.verified(path, pin["answers"]))
    arm = data["arm"]
    if data["inputs"] != stamp or len(arm["rows"]) != len(prompts):
        raise ValueError("Changed first response inputs")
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


def scores(packets, current, historical):
    """Adapt only the two in-memory slots of the common scorer, then restore real names."""
    if set(packets) != set(current) or set(packets) != set(historical) or len(packets) != 9:
        raise ValueError("Missing exercise checks")
    names = {BASE: initial.BASE, KEY: initial.KEY}
    slots = {style: slot for slot, style in archive.STYLE_SLOTS.items()}
    packet_slots, votes, prior = {}, {}, {}
    for name, (rows, arms) in packets.items():
        before, after = historical[name], current[name]
        control = before["decisions"]
        actual = set(MODELS) if name in STYLES else {BASE, KEY}
        if (set(arms) != actual or set(after["decisions"]) != {KEY}
                or set(control) != (set(archive.MODELS) if name in STYLES else {BASE})
                or before["positive_controls"] != 24 or after["positive_controls"] != 24):
            raise ValueError("Incomplete model arms or controls")
        slot = slots.get(name, name)
        packet_slots[slot] = rows, {names.get(k, k): v for k, v in arms.items()}
        decisions = {initial.KEY: after["decisions"][KEY]}
        if name in STYLES:
            decisions.update({names.get(k, k): control[k] for k in MODELS if k != KEY})
        else:
            prior[slot] = control[BASE]
        votes[slot] = dict(positive_controls=24, decisions=decisions)
    combined, retained = initial.scores(packet_slots, votes, prior)
    status = {key: dict(Counter(v for s in STYLES
                                for v in votes[slots[s]]["decisions"][names.get(key, key)].values()))
              for key in MODELS}
    labels = {slot: name for name, slot in names.items()}

    def restore(group):
        return {archive.STYLE_SLOTS.get(k, k): dict(row, counts={labels.get(m, m): n
                for m, n in row["counts"].items()}) for k, row in group.items()}

    return restore(combined), restore(retained), status


def verify_prior(result, report):
    for group in ("scores", "retention"):
        for slot, row in report[group].items():
            now = result[group][archive.STYLE_SLOTS.get(slot, slot)]
            expected = {BASE if k == report["score_key"] else k: n
                        for k, n in row["counts"].items() if k != archive.BASE}
            if (now["total"] != row["total"] or KEY not in now["counts"]
                    or {k: n for k, n in now["counts"].items() if k != KEY} != expected):
                raise ValueError("Changed baseline exercise scores")
    for k in MODELS:
        if k != KEY and result["code_status"][k] != report["code_status"][initial.KEY if k == BASE else k]:
            raise ValueError("Changed baseline code status")


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    seal = digest(PIN)
    packets = archive.suites(read())
    report, _, checks = previous()
    if seal != digest(PIN):
        raise ValueError("Changed submissions")
    if grade and not VERDICTS.exists():
        votes = {}
        for name, (cases, arms) in packets.items():
            print("Checking", KEY, name, flush=True)
            votes[name] = old.grade_code(cases, {KEY: arms[KEY]})
        save(VERDICTS, dict(first=seal, checks=votes))
    sha = digest(VERDICTS) if grade else json.loads(REPORT.read_text())["verdicts"]
    evidence = json.loads(public_worker.verified(VERDICTS, sha))
    if (evidence["first"] != seal or digest(PIN) != seal
            or identity() != json.loads(PIN.read_text())["identity"]):
        raise ValueError("Changed exercise evidence")
    combined, retained, status = scores(packets, evidence["checks"], checks)
    record = dict(candidate=KEY, baseline=BASE, first=seal, verdicts=sha, positive_controls=48,
                  retention_controls=168, scores=combined, retention=retained, code_status=status)
    verify_prior(record, report)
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
    if sys.argv[1:2] == ["--worker"]:
        json.dump(generate(sys.argv[2], json.load(sys.stdin)), sys.stdout, allow_nan=False)
        raise SystemExit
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
