"""Second independent reading sample. Never included in model selection."""
import argparse
import json
from pathlib import Path

from evals import confirm26, nano26_collect as collect, nano26_controls as controls
from evals import nano26_grades as grades, nano26_worker as worker, public, public_worker, unseen22
from evals.nano12_controls import prompts, protocol, save
from model.nano11.sources import digest, normal
from model.nano.tokenizer import USER, ASSISTANT
from model.nano26 import lessons, pilot, prepare, runtime

FIRST = controls.CACHE / "confirmation.json"
PINS = Path(__file__).with_name("nano26_confirm_first.json")
REPORT = Path(__file__).with_suffix(".json")


def screen(cases):
    """Screen against prior requests, all reviewed reading and actual packed exposures."""
    validate_packet(cases)
    held = prepare.protected().exact
    held.update(normal(q) for _, q, _ in lessons.training())
    pool = prepare.read()
    held.update(normal(q) for k in ("control", "replay") for _, q, _ in pool[k])
    tok = prepare.Tokenizer()
    for matrix in pilot.inputs()[1].values():
        for window in matrix:
            parts = []
            for i in window.tolist():
                if i in (pilot.BOS, pilot.EOS, USER, ASSISTANT):
                    if parts:
                        held.add(normal(tok.decode(parts)))
                        parts.clear()
                else:
                    parts.append(i)
            if parts:
                raise ValueError("Unterminated pilot example")
    check = prepare.Filter(held)
    if any(check.matches(c["prompt"]) for c in cases):
        raise ValueError("Overlapping second assessment")
    return public.digest(sorted(held))


def validate_packet(cases):
    if (len(cases) != 80 or len({c["id"] for c in cases}) != 80
            or len({normal(c["prompt"]) for c in cases}) != 80
            or len({c["pair"] for c in cases}) != 40
            or any(a["pair"] != b["pair"] or a["expected"] == b["expected"]
                   for a,b in zip(cases[::2], cases[1::2], strict=True))
            or any(c["suite"] != "instruction" or c["form"] != "literal"
                   or type(c["expected"]) is not str or not c["expected"].strip() for c in cases)):
        raise ValueError("Incomplete or nonliteral assessment")


def identity(cases):
    validate_packet(cases)
    runtime.verify()
    primary = json.loads(collect.PINS.read_text())["identity"]["files"]
    if any(digest(prepare.ROOT / path) != value for path, value in primary.items()):
        raise ValueError("Primary model or comparison protocol changed")
    report = collect.PINS.with_name("nano26_results.json")
    if report.exists() and json.loads(report.read_text())["first"] != digest(collect.PINS):
        raise ValueError("Different primary assessment")
    return dict(protocol=protocol(cases), tasks=public.digest(cases), files=prepare.files([
        Path(m.__file__) for m in (confirm26, worker, grades, collect, controls, unseen22)
    ] + [Path(__file__), runtime.PIN, collect.PINS, controls.PINS, pilot.INDEX]))


def generate(cases):
    stamp = identity(cases)
    if PINS.exists():
        raise FileExistsError(PINS)
    exclusions = screen(cases)
    if not FIRST.exists():
        runs = {}
        for name in ("controls", "candidate"):
            runs.update(controls.runner.invoke(worker, cases, name))
        runs[controls.QWEN] = public.infer(controls.QWEN, prompts(cases))
        save(FIRST, dict(identity=stamp, runs=runs))
    if identity(cases) != stamp:
        raise ValueError("Second assessment changed")
    pins = dict(identity=stamp, exclusions=exclusions, first=digest(FIRST))
    verified(cases, pins)
    save(PINS, pins)


def verified(cases, pins):
    data = json.loads(public_worker.verified(FIRST, pins["first"]))
    if (pins["identity"] != identity(cases) or data["identity"] != pins["identity"]
            or set(data["runs"]) != set(grades.MODELS)):
        raise ValueError("Different confirmation protocol")
    arms = {}
    prior = controls.read()[controls.QWEN]["provenance"]
    for key, arm in data["runs"].items():
        if key == controls.QWEN:
            controls.runner.validate(key, dict(packet=protocol(cases), run=arm), cases)
            if arm["provenance"] != prior:
                raise ValueError("Changed Qwen reference")
        rows = controls.nano24_controls.validate(cases, arm, key)["cases"]
        if any(type(r[k]) is not int for r in rows for k in ("prompt_tokens", "generation_tokens")):
            raise ValueError("Invalid token counts")
        if key in (worker.RAW,worker.OLD,worker.PARENT) and any(r["route"] != "language" for r in rows):
            raise ValueError("Invalid raw confirmation route")
        arms[key] = dict(reading=rows)
    collect.replay(dict(reading=cases), arms, runtime.Decoder(None, json.loads(runtime.PARAMS.read_text())))
    for model in grades.MODELS:
        if model != controls.QWEN and any(a["prompt_tokens"] != b["prompt_tokens"]
                for a,b in zip(arms[model]["reading"], arms[worker.BASE]["reading"], strict=True)):
            raise ValueError("Unmatched context")
    return arms


def score(cases):
    arms = verified(cases, json.loads(PINS.read_text()))
    items = []
    for i, c in enumerate(cases):
        records = {}
        for model in grades.MODELS:
            row = arms[model]["reading"][i]
            records[model] = dict(id=c["id"], suite=c["suite"], passed=unseen22.grade(c,row["answer"]))
        items.append((c,records))
    return dict(first=digest(PINS), reading=grades._report(items, paired=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect","recount"))
    rows = confirm26.cases()
    collecting = parser.parse_args().action == "collect"
    if collecting and not PINS.exists():
        generate(rows)
    elif screen(rows) != json.loads(PINS.read_text())["exclusions"]:
        raise ValueError("Changed exclusions")
    result = score(rows)
    if collecting and not REPORT.exists():
        save(REPORT, result)
    if result != json.loads(REPORT.read_text()):
        raise ValueError("Changed confirmation")
    print(result["reading"]["counts"], result["reading"]["complete"])
