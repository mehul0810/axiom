"""Seal standalone answers, grade admitted functions once, or recount without executing."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals import nano30_tasks as old, nano31_tasks as prior
from evals.nano30_tasks import CAP, nano, public, public_worker, save, digest
from evals.nano26_grades import _change

BASE, KEY = prior.KEY, "nano-3.2"
MODELS = (BASE, KEY, *prior.MODELS[2:])


def candidate_id():
    from model.nano32 import runtime
    pin = runtime.verify()
    return dict(weights=pin["weights"], parent=pin["parent"], format="roles")


def generate(key, prompts):
    if (key not in MODELS or not isinstance(prompts, list) or len(prompts) != 48
            or any(type(q) is not str or not q.strip() or len(q) > 4096 for q in prompts)):
        raise ValueError("Expected one decoder and 48 unlabeled prompts")
    if key != KEY:
        return prior.generate(key, prompts)
    planner = old.Planner("eco")
    with old.model_session("benchmark", planner=planner):
        import mlx.core as mx
        from model.nano32 import runtime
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


from evals import nano31_confirm as extra, nano31_wording as wording
from evals.nano32_code_cases import STYLES
from model.nano32 import prepare

PIN = Path(__file__).with_name("nano32_tasks_first.json")
REPORT = Path(__file__).with_suffix(".json")
RUN = prepare.RUN / "tasks"
VERDICTS = RUN / "verdicts.json"


def check_pairs(rows):
    if (len(rows) != 48 or len({r["id"] for r in rows}) != 48
            or len({r["prompt"] for r in rows}) != 48
            or len({r["tests"] for r in rows}) != 24
            or any(r["suite"] != "code" or r["style"] != STYLES[i//24]
                   or r["tests"].count("assert ") != 10 for i, r in enumerate(rows))
            or any((a["expected"], a["tests"]) != (b["expected"], b["tests"])
                   for a, b in zip(rows[:24], rows[24:], strict=True))):
        raise ValueError("Incomplete or mismatched function pairs")


def packet():
    rows = prepare.held()[1]
    check_pairs(rows)
    return rows


def identity():
    """Require the same historical decoders, scoring sources and generation settings."""
    from model.nano32 import runtime
    previous = prior.identity(prior.packet(), old.packet())
    if previous != json.loads(prior.PIN.read_text())["identity"]:
        raise ValueError("Changed 3.1 comparison")
    models = {k: candidate_id() if k == KEY else previous["models"][k] for k in MODELS}
    files = prepare.files([Path(__file__), Path(runtime.__file__), Path(prepare.__file__),
                           Path(wording.__file__), Path(extra.__file__), runtime.PIN, prepare.PIN,
                           prior.PIN, prior.REPORT, wording.PIN, wording.REPORT, extra.REPORT])
    return dict(previous, files={**previous["files"], **files}, models=models,
                tasks=public.digest(packet()), retention=public.digest(wording.variants()),
                exercises=[previous["retention"], previous["tasks"]])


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
    data = json.loads(public_worker.verified(path, pin["runs"][name]))
    if data.get("inputs") != inputs or set(data) != {"inputs", "arm"}:
        raise ValueError("Different collection packet")
    return old.validate(data["arm"], key, info)


def read(collect=False):
    if collect:
        if PIN.exists():
            raise FileExistsError(PIN)
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    stamp = identity()
    pin = dict(identity=stamp, runs={}) if collect else json.loads(PIN.read_text())
    if pin["identity"] != stamp:
        raise ValueError("Changed task or model fingerprint")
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
        raise ValueError("Unmatched standalone comparison")
    if collect:
        save(PIN, pin)
    return groups


def historical_votes():
    """Load only verdicts bound to the original response seals and extra probes."""
    def verified(module, field="verdicts"):
        report = json.loads(module.REPORT.read_text())
        data = json.loads(public_worker.verified(module.VERDICTS, report[field]))
        pin = prior.PIN if module is extra else module.PIN
        if report["first"] != digest(pin) or data.get("identity", data)["first"] != report["first"]:
            raise ValueError("Different historical responses")
        return data

    main = verified(prior)
    probes = verified(extra, "additional")
    diagnostic = verified(wording)["votes"]
    stamp = probes["identity"]
    if (stamp["primary"] != digest(prior.REPORT) or stamp["verdicts"] != digest(prior.VERDICTS)
            or stamp["source"] != digest(Path(extra.__file__))
            or stamp["input_digest"] != public.digest(extra.lists())):
        raise ValueError("Changed independent checks")
    records = {"30": main["past"], "31": main["fresh"], "31_extra": probes}
    for name in wording.MODES:
        records[name], records[name + "_extra"] = diagnostic[name]
    if any(r["positive_controls"] != 24 for r in records.values()):
        raise ValueError("Incomplete historical controls")
    return {name: row["decisions"][BASE] for name, row in records.items()}


def suites(groups):
    """Each grade_code call checks 24 references. Reuse the exact submitted answers."""
    result = {k: groups[k] for k in ("30", "31")}
    for packet_name, names in (("fresh", STYLES), ("wording", wording.MODES)):
        cases, arms = groups[packet_name]
        if packet_name == "fresh":
            check_pairs(cases)
        for i, name in enumerate(names):
            section = slice(24*i, 24*(i+1))
            result[name] = cases[section], {k: rows[section] for k, rows in arms.items()}
    cases, arms = groups["31"]
    inputs = extra.lists()
    probes = [extra.probes(r, inputs) for r in cases if r["suite"] == "code"]
    for name in ("31", *wording.MODES):
        cases, arms = result[name]
        if [c["id"] for c in cases if c["suite"] == "code"] != [r["id"] for r in probes]:
            raise ValueError("Mismatched independent probes")
        result[name + "_extra"] = probes, {
            k: [r for c, r in zip(cases, rows, strict=True) if c["suite"] == "code"]
            for k, rows in arms.items()}
    return result


def outcomes(cases, arms, votes, *, historical=False):
    ids = {c["id"] for c in cases if c["suite"] == "code"}
    if set(arms) != set(votes) or len(ids) != 24 or any(set(v) != ids for v in votes.values()):
        raise ValueError("Missing model or Python verdicts")
    results = {}
    for key, rows in arms.items():
        results[key] = []
        for case, response in zip(cases, rows, strict=True):
            suite = old.subset(case) if historical else case["suite"]
            text = response["answer"]
            if suite == "code":
                state = votes[key][case["id"]]
                if (state not in {"passed", "failed", "rejected"}
                        or (state == "rejected") != (old.admissible(text) is None)):
                    raise ValueError("Mismatched Python verdict")
                passed = state == "passed"
            else:
                passed = text.strip() == case["expected"]
            results[key].append(dict(id=case["id"], suite=suite, passed=passed))
    return results


def summary(rows, paired=False):
    return dict(total=len(rows[KEY]), counts={k: sum(r["passed"] for r in v) for k, v in rows.items()},
                raw=_change(rows[BASE], rows[KEY], cluster=paired, track=True))


def scores(packets, votes, previous):
    if set(packets) != set(votes) or set(previous) != set(packets) - set(STYLES):
        raise ValueError("Missing or unexpected checks")
    styles, retention = {}, {}
    for name, (cases, arms) in packets.items():
        fresh = name in STYLES
        decisions = votes[name]["decisions"]
        if (votes[name]["positive_controls"] != 24 or set(decisions) != (set(MODELS) if fresh else {KEY})
                or set(arms) != (set(MODELS) if fresh else {BASE, KEY})):
            raise ValueError("Unmatched checks or models")
        if not fresh:
            decisions = {BASE: previous[name], **decisions}
        rows = outcomes(cases, arms, decisions, historical=name == "30")
        if fresh:
            styles[name] = rows
        elif name in ("30", "31"):
            subsets = (dict(code={"code"}, reason={"route", "arithmetic"}, route={"route"},
                            arithmetic={"arithmetic"}) if name == "30" else
                       dict(code={"code"}, one={"one"}, two={"two"}, arithmetic={"one", "two"}))
            for label, keep in subsets.items():
                retention[label + name] = summary({k: [r for r in v if r["suite"] in keep]
                                                  for k, v in rows.items()})
        else:
            retention["code31_extra" if name == "31_extra" else name] = summary(rows)
    first, second = (styles[name] for name in STYLES)
    both, combined = {}, {}
    for k in MODELS:
        pairs = list(zip(first[k], second[k], strict=True))
        both[k] = [dict(a, passed=a["passed"] and b["passed"]) for a, b in pairs]
        combined[k] = [r for pair in pairs for r in pair]
    fresh = {name: summary(rows) for name, rows in styles.items()}
    fresh.update(both=summary(both), code=summary(combined, paired=True))
    return fresh, retention


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    seal = digest(PIN)
    packets = suites(read())
    previous = historical_votes()
    if digest(PIN) != seal:
        raise ValueError("Changed first responses")
    if grade and not VERDICTS.exists():
        checks = {}
        for name, (cases, arms) in packets.items():
            print("Checking", name, flush=True)
            checks[name] = old.grade_code(cases, arms if name in STYLES else {KEY: arms[KEY]})
        save(VERDICTS, dict(first=seal, checks=checks))
    sha = digest(VERDICTS) if grade else json.loads(REPORT.read_text())["verdicts"]
    evidence = json.loads(public_worker.verified(VERDICTS, sha))
    if (evidence["first"] != seal or digest(PIN) != seal
            or identity() != json.loads(PIN.read_text())["identity"]):
        raise ValueError("Changed responses or controls")
    votes = evidence["checks"]
    fresh, retention = scores(packets, votes, previous)
    status = {k: dict(Counter(v for s in STYLES for v in votes[s]["decisions"][k].values()))
              for k in MODELS}
    record = dict(first=seal, verdicts=sha, positive_controls=48, retention_controls=24*len(previous),
                  scores=fresh, retention=retention, code_status=status)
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
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--collect", action="store_true")
    action.add_argument("--grade", action="store_true")
    args = parser.parse_args()
    if args.collect:
        read(True)
        print("Sealed", digest(PIN))
    else:
        assess(args.grade)
