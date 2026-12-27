"""Collect first responses before grading Python and arithmetic. Default to a CPU recount."""
import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import re
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals import nano30_tasks as prior
from evals.nano30_tasks import CAP, CONTEXT, nano, public, public_worker, save, digest
from evals.nano26_grades import _change

BASE, KEY = prior.KEY, "nano-3.1"
MODELS = (BASE, KEY, *prior.peers.REPOS, prior.raw.QWEN)


def candidate_id():
    from model.nano31 import runtime
    pin = runtime.verify()
    return dict(weights=pin["weights"], parent=pin["parent"], format="roles")


def generate(key, prompts):
    if key not in MODELS:
        raise ValueError("Unknown decoder")
    if key != KEY:
        return prior.generate(key, prompts)
    if (not isinstance(prompts, list) or len(prompts) != 48
            or any(not isinstance(q, str) or not q.strip() or len(q) > 4096 for q in prompts)):
        raise ValueError("Expected 48 unlabeled prompts")
    planner = prior.Planner("eco")
    with prior.model_session("benchmark", planner=planner):
        import mlx.core as mx
        from model.nano31 import runtime
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        info = candidate_id()
        tok, net = nano.Tokenizer(), runtime.load()
        rows = []
        for i, prompt in enumerate(prompts):
            if planner(CAP).check().max_tokens < CAP:
                raise ValueError("Insufficient output budget")
            ids = nano.prompt_ids(tok, prompt, CAP)
            text, stop, count = nano.generate_counted(mx, net, tok, ids, CAP)
            rows.append(dict(index=i, prompt_tokens=len(ids), generation_tokens=count,
                             answer=text, stopped=stop))
        return dict(key=key, info=info, rows=rows)


if __name__ == "__main__" and sys.argv[1:2] == ["--worker"]:
    json.dump(generate(sys.argv[2], json.load(sys.stdin)), sys.stdout, allow_nan=False)
    raise SystemExit


from model.nano31 import prepare

PIN = Path(__file__).with_name("nano31_tasks_first.json")
REPORT = Path(__file__).with_suffix(".json")
RUN = prepare.RUN / "tasks"
VERDICTS = RUN / "verdicts.json"


def packet():
    rows = prepare.held()[2]
    if (len({r["id"] for r in rows}) != 48 or len({r["prompt"] for r in rows}) != 48
            or Counter(r["suite"] for r in rows) != {"code": 24, "one": 12, "two": 12}
            or any(r["tests"].count("assert ") != 10 if r["suite"] == "code"
                   else not re.fullmatch(r"-?\d+", r["expected"]) for r in rows)):
        raise ValueError("Invalid exercise packet")
    return rows


def identity(fresh, past):
    from model.nano31 import runtime
    previous = json.loads(prior.PIN.read_text())["identity"]
    grades = json.loads(prior.REPORT.read_text())
    files = [prepare.ROOT / f for f in set(previous["files"]) | set(grades["files"])]
    current = prepare.files(files)
    models = {k: candidate_id() if k == KEY else prior.model_id(k) for k in MODELS}
    versions = {key: version(key) for key in ("mlx", "mlx-lm", "tokenizers", "transformers")}
    if (previous["tasks"] != public.digest(past) or previous["versions"] != versions
            or previous["cap"] != CAP or previous["context"] != CONTEXT
            or previous["device"] != "gpu" or previous["decoding"] != "greedy"
            or any(models[k] != previous["models"][k] for k in MODELS if k != KEY)
            or any(current[f] != h for d in (previous, grades) for f, h in d["files"].items())):
        raise ValueError("Changed historical comparison")
    current.update(prepare.files([Path(__file__), Path(runtime.__file__), Path(prepare.__file__),
                                  Path(public_worker.__file__), runtime.PIN, prepare.PIN, prior.REPORT]))
    return dict(files=current, tasks=public.digest(fresh), retention=previous["tasks"], models=models,
                versions=versions, cap=CAP, context=CONTEXT, device="gpu", decoding="greedy")


def baseline():
    """Only reuse the exact 3.0 responses tied to the old prompts and checks."""
    pin = json.loads(prior.PIN.read_text())
    path = prior.RUN / (BASE + ".json")
    data = json.loads(public_worker.verified(path, pin["runs"][BASE]))
    if data["identity"] != pin["identity"]:
        raise ValueError("Changed historical inputs")
    return prior.validate(data["arm"], BASE, pin["identity"]["models"][BASE])


def once(key, group, cases, pin, collect):
    name = key if group == "fresh" else "retention"
    path = RUN / (name + ".json")
    prompts = [r["prompt"] for r in cases]
    inputs = dict(identity=pin["identity"], group=group, prompts=public.digest(prompts))
    info = pin["identity"]["models"][key]
    if collect:
        if not path.exists():
            print("Collecting", group, key, flush=True)
            proc = subprocess.run([sys.executable, "-IB", __file__, "--worker", key],
                                  input=json.dumps(prompts), text=True, check=True,
                                  stdout=subprocess.PIPE, timeout=2400)
            arm = json.loads(proc.stdout)
            prior.validate(arm, key, info)
            save(path, dict(inputs=inputs, arm=arm))
        pin["runs"][name] = digest(path)
    data = json.loads(public_worker.verified(path, pin["runs"][name]))
    if not isinstance(data, dict) or set(data) != {"inputs", "arm"} or data["inputs"] != inputs:
        raise ValueError("Different collection packet")
    return prior.validate(data["arm"], key, info)


def read(collect=False):
    if collect:
        if PIN.exists():
            raise FileExistsError(PIN)
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    fresh, past = packet(), prior.packet()
    stamp = identity(fresh, past)
    pin = dict(identity=stamp, runs={}) if collect else json.loads(PIN.read_text())
    if pin["identity"] != stamp:
        raise ValueError("Changed task or model fingerprint")
    old = {BASE: baseline(), KEY: once(KEY, "retention", past, pin, collect)}
    arms = {k: once(k, "fresh", fresh, pin, collect) for k in MODELS}
    if (set(pin["runs"]) != {*MODELS, "retention"} or stamp != identity(packet(), prior.packet())
            or any(a["prompt_tokens"] != b["prompt_tokens"] for pair in (arms, old)
                   for a, b in zip(pair[BASE], pair[KEY], strict=True))):
        raise ValueError("Unmatched standalone comparison")
    if collect:
        save(PIN, pin)
    return (fresh, arms), (past, old)


def scores(cases, arms, votes, *, historical=False):
    models = (BASE, KEY) if historical else MODELS
    if set(arms) != set(models) or set(votes) != set(models):
        raise ValueError("Missing standalone model")
    groups = ({"code": {"code"}, "reason": {"route", "arithmetic"},
               "route": {"route"}, "arithmetic": {"arithmetic"}} if historical else
              {"code": {"code"}, "one": {"one"}, "two": {"two"}, "arithmetic": {"one", "two"}})
    ids = {c["id"] for c in cases if c["suite"] == "code"}
    graded = {}
    for key in models:
        if set(votes[key]) != ids:
            raise ValueError("Missing Python verdicts")
        rows = []
        for case, answer in zip(cases, arms[key], strict=True):
            suite = prior.subset(case) if historical else case["suite"]
            text = answer["answer"]
            if suite == "code":
                status = votes[key][case["id"]]
                if (status not in {"passed", "failed", "rejected"}
                        or (status == "rejected") != (prior.admissible(text) is None)):
                    raise ValueError("Mismatched Python verdict")
                passed = status == "passed"
            else:
                passed = text.strip() == case["expected"]
            rows.append(dict(id=case["id"], suite=suite, passed=passed))
        graded[key] = rows
    result = {}
    for name, suites in groups.items():
        subset = {k: [r for r in rows if r["suite"] in suites] for k, rows in graded.items()}
        counts = {k: sum(r["passed"] for r in v) for k, v in subset.items()}
        result[name] = dict(total=len(subset[KEY]), counts=counts,
                            raw=_change(subset[BASE], subset[KEY], track=True))
    return result


def historical_votes():
    report = json.loads(prior.REPORT.read_text())
    votes = json.loads(public_worker.verified(prior.VERDICTS, report["verdicts"]))
    if votes["files"] != report["files"] or votes["positive_controls"] != 24:
        raise ValueError("Wrong historical grader")
    return votes["decisions"][BASE]


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    seal = digest(PIN)
    (fresh, arms), (past, old) = read()
    base = historical_votes()
    if seal != digest(PIN):
        raise ValueError("Changed response record")
    if grade and not VERDICTS.exists():
        print("Checking both sets of Python controls and admitted functions", flush=True)
        save(VERDICTS, dict(first=seal, fresh=prior.grade_code(fresh, arms),
                            past=prior.grade_code(past, {KEY: old[KEY]})))
    sha = digest(VERDICTS) if grade else json.loads(REPORT.read_text())["verdicts"]
    votes = json.loads(public_worker.verified(VERDICTS, sha))
    if (votes["first"] != seal or digest(PIN) != seal or set(votes["past"]["decisions"]) != {KEY}
            or any(votes[k]["positive_controls"] != 24 for k in ("fresh", "past"))
            or identity(packet(), prior.packet()) != json.loads(PIN.read_text())["identity"]):
        raise ValueError("Changed checks or Python controls")
    decisions = votes["fresh"]["decisions"]
    previous = scores(past, old, {BASE: base, **votes["past"]["decisions"]}, historical=True)
    published = json.loads(prior.REPORT.read_text())["scores"]
    if any(row["counts"][BASE] != published[name]["counts"][BASE] for name, row in previous.items()):
        raise ValueError("Different historical score")
    diagnostics = {}
    for k, rows in arms.items():
        math = [r for c, r in zip(fresh, rows, strict=True) if c["suite"] != "code"]
        diagnostics[k] = dict(integers=sum(bool(re.fullmatch(r"-?\d+", r["answer"].strip())) for r in math),
                              capped=sum(not r["stopped"] for r in math))
    record = dict(first=seal, verdicts=sha, positive_controls=24, retention_controls=24,
                  code_status={k: dict(Counter(v.values())) for k, v in decisions.items()},
                  arithmetic_format=diagnostics, scores=scores(fresh, arms, decisions), retention=previous)
    if grade:
        save(REPORT, record)
    if json.loads(REPORT.read_text()) != record:
        raise ValueError("Different exercise recount")
    for group in ("scores", "retention"):
        for k, row in record[group].items():
            print(group, k, "of", row["total"], row["counts"],
                  "gains", row["raw"]["gains"], "losses", row["raw"]["losses"])
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--collect", action="store_true", help="collect first responses on MLX once")
    actions.add_argument("--grade", action="store_true", help="grade Python in isolation once")
    args = parser.parse_args()
    if args.collect:
        read(True)
        print("Sealed", digest(PIN))
    else:
        assess(args.grade)
