"""Check the unchanged guarded preview on new computation and reading pairs."""
import argparse
import json
from pathlib import Path

from evals import freshguard26, nano26_collect as collect, nano26_controls as controls
from evals import nano26_confirmation as second, nano26_grades as grades, nano26_recovery as recovery
from evals import nano26_worker as worker, public, public_worker
from evals.nano12_controls import prompts, protocol, save
from model.nano11.sources import digest, normal
from model.nano26 import guarded, prepare, runtime

FIRST = controls.CACHE / "guard-check.json"
PINS = Path(__file__).with_name("nano26_guard_first.json")
REPORT = Path(__file__).with_suffix(".json")


def validate(rows):
    if (len(rows) != 120 or len({r["id"] for r in rows}) != 120
            or len({normal(r["prompt"]) for r in rows}) != 120
            or len({r["pair"] for r in rows}) != 60
            or [r["section"] for r in rows] != ["reading"]*80 + ["computation"]*40):
        raise ValueError("Incomplete recovery check")
    # The preceding literal-pair protocol verifies 40 pairs at a time.
    for window in (rows[:80], rows[40:]):
        second.validate_packet(window)


def exclusions(rows):
    validate(rows)
    prior = prepare.Filter({normal(r["prompt"]) for r in second.confirm26.cases()})
    if any(prior.matches(r["prompt"]) for r in rows):
        raise ValueError("Overlapping confirmation examples")
    screens = [second.screen(block) for block in (rows[:80], rows[40:])]
    if screens[0] != screens[1]:
        raise ValueError("Changing training exclusions")
    return screens[0]


def identity(rows):
    validate(rows)
    guard = guarded.verify()
    old = second.identity(second.confirm26.cases())
    if old != json.loads(second.PINS.read_text())["identity"]:
        raise ValueError("Changed first comparison")
    replay = json.loads(recovery.REPORT.read_text())
    if (replay["guarded"] != guard or replay["source"] != digest(Path(recovery.__file__))
            or replay["original"] != digest(recovery.primary.REPORT)
            or replay["confirmation"] != digest(second.REPORT)):
        raise ValueError("Recovery changed after replay")
    paths = [Path(__file__), Path(freshguard26.__file__), guarded.PIN,
             runtime.HERE / "RECOVERY.md", recovery.REPORT, second.PINS]
    return dict(tasks=public.digest(rows), protocol=protocol(rows), files=prepare.files(paths))


def checked(rows, pins):
    packet = json.loads(public_worker.verified(FIRST, pins["first"]))
    if (identity(rows) != pins["identity"] or packet["identity"] != pins["identity"]
            or set(packet["runs"]) != set(grades.MODELS)):
        raise ValueError("Wrong recovery models or responses")
    arms = {}
    for key, arm in packet["runs"].items():
        if key == controls.QWEN:
            controls.runner.validate(key, dict(packet=protocol(rows), run=arm), rows)
            if arm["provenance"] != controls.read()[key]["provenance"]:
                raise ValueError("Changed raw Qwen")
        replies = controls.nano24_controls.validate(rows, arm, key)["cases"]
        if key in (worker.RAW, worker.OLD, worker.PARENT) and any(r["route"] != "language" for r in replies):
            raise ValueError("Invalid raw route")
        arms[key] = dict(check=replies)
    for key, arm in arms.items():
        for a, b in zip(arm["check"], arms[worker.BASE]["check"], strict=True):
            if (type(a["prompt_tokens"]) is not int or type(a["generation_tokens"]) is not int
                    or key != controls.QWEN and a["prompt_tokens"] != b["prompt_tokens"]):
                raise ValueError("Invalid recovery context or budget")
    groups = dict(check=rows)
    policy = runtime.Decoder(None, json.loads(runtime.PARAMS.read_text()))
    collect.replay(groups, arms, policy)
    return arms, recovery.apply(groups, arms)


def interventions(rows, original, restored):
    before, after = [], []
    changed = numeric = 0
    for case, a, b in zip(rows, original, restored, strict=True):
        if a != b:
            changed += 1
            numeric += any(i.isdigit() for i in b["answer"])
        for dest, answer in ((before,a),(after,b)):
            dest.append(dict(id=case["id"], suite=case["suite"],
                             passed=second.unseen22.grade(case,answer["answer"])))
    return dict(changed=changed, protected_numeric=numeric,
                original_correct=sum(v["passed"] for v in before),
                transition=grades._change(before, after, cluster=True, track=True))


def evaluate(rows, collect_once):
    stamp = identity(rows)
    screen = exclusions(rows)
    if collect_once and not PINS.exists():
        if not FIRST.exists():
            runs = {}
            for name in ("controls", "candidate"):
                runs.update(controls.runner.invoke(worker, rows, name))
            runs[controls.QWEN] = public.infer(controls.QWEN, prompts(rows))
            save(FIRST, dict(identity=stamp, runs=runs))
        pins = dict(identity=stamp, exclusions=screen, first=digest(FIRST))
        trial, arms = checked(rows, pins)
        save(PINS, pins)
    else:
        pins = json.loads(PINS.read_text())
        if screen != pins["exclusions"]:
            raise ValueError("Changed exclusions")
        trial, arms = checked(rows, pins)
    result = dict(first=digest(PINS), preview="guarded", vs_original={})
    for name, sl in (("reading",slice(80)), ("computation",slice(80,None)), ("overall",slice(None))):
        subset = {key: dict(check=arm["check"][sl]) for key,arm in arms.items()}
        result[name] = recovery.literal(rows[sl], subset, group="check")
        result["vs_original"][name] = interventions(
            rows[sl], trial[worker.KEY]["check"][sl], subset[worker.KEY]["check"])
    if identity(rows) != stamp:
        raise ValueError("Changed recovery during check")
    if collect_once and not REPORT.exists():
        save(REPORT, result)
    if json.loads(REPORT.read_text()) != result:
        raise ValueError("Changed independent grades")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect","recount"))
    report = evaluate(freshguard26.cases(), parser.parse_args().action == "collect")
    for name in ("reading","computation","overall"):
        print(name, report[name]["counts"], report[name]["complete"])
