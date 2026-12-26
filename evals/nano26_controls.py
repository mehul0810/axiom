"""Freeze independent prompts and ungraded reference answers before fitting."""
from collections import Counter
import json
from pathlib import Path

from evals import nano18_controls as runner, nano24_controls, nano25_controls as old
from evals import nano25_check, nano25_format, nano26_worker as worker, public, public_worker
from evals import unseen22, unseen26
from evals.nano12_controls import prompts, protocol, save
from model.nano.data import ROOT
from model.nano11.sources import digest, normal
from model.nano21.prepare import Filter
from model.nano25 import prepare, runtime

QWEN = old.QWEN
CACHE = public.CACHE / "nano26"
PINS = Path(__file__).with_suffix(".json")
PLAN = ROOT / "model/nano26/PLAN.md"


def packets():
    broad, reading = unseen26.cases(), unseen26.comprehension()
    rows = broad + reading
    if (len({r["id"] for r in rows}) != 400 or len({normal(r["prompt"]) for r in rows}) != 400
            or [r["suite"] for r in rows] != ["instruction"]*100 + ["implementation"]*100 + ["instruction"]*200
            or sorted(Counter(r["cell"] for r in reading).values()) != [50]*4):
        raise ValueError("Incomplete or duplicated independent test")
    for section in (broad[:100], broad[100:], reading):
        if (len({r["pair"] for r in section}) != len(section)//2
                or any(a["pair"] != b["pair"] for a, b in zip(section[::2], section[1::2], strict=True))):
            raise ValueError("Broken test pair")
    return dict(instruction=broad[:100], implementation=broad[100:], reading=reading)


def cases():
    return [r for rows in packets().values() for r in rows]


def reserve():
    pool, _ = prepare.read()
    held = old.reserve().exact | {normal(c["prompt"]) for c in
                                  nano25_check.packet.cases() + nano25_format.corrected()}
    prior = {normal(q) for group in pool.values() for _, q, _ in group}
    screen = Filter(prior | held)
    conflicts = [c["id"] for c in cases() if screen.matches(c["prompt"])]
    if conflicts:
        raise ValueError(f"Earlier overlap in {len(conflicts)} prompts: {conflicts[:12]}")
    return Filter(held | {normal(c["prompt"]) for c in cases()} |
                  {normal(q) for _, q, _ in pool["guard"] + pool["dev"]})


def identity(rows):
    runtime.verify()
    files = [Path(m.__file__) for m in (worker, runner, unseen22, unseen26, old, nano24_controls)]
    files += [Path(__file__), PLAN, runtime.PIN, old.PINS, prepare.DATA / "manifest.json"]
    return dict(procedure=protocol(rows), tasks=public.digest(rows),
                files={str(p.relative_to(ROOT)): digest(p) for p in files})


def read(collect=False):
    rows = cases()
    stamp = identity(rows)
    if collect:
        if PINS.exists():
            raise FileExistsError(PINS)
        CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)
        print("Reserved strings", len(reserve().exact), flush=True)
    result = {}
    pins = dict(identity=stamp, runs={})
    for name in ("controls", QWEN):
        path = CACHE / (name + ".json")
        if collect and not path.exists():
            print("Collecting", name, len(rows), flush=True)
            run = (runner.invoke(worker, rows, "controls") if name == "controls"
                   else public.infer(QWEN, prompts(rows)))
            save(path, dict(identity=stamp, packet=stamp["procedure"], run=run))
        pins["runs"][name] = digest(path)
        record = json.loads(public_worker.verified(path, pins["runs"][name]))
        if record["identity"] != stamp or record["packet"] != stamp["procedure"]:
            raise ValueError("Changed control inputs")
        arms = record["run"] if name == "controls" else {QWEN: runner.validate(QWEN, record, rows)}
        for key in (worker.BASE, worker.OLD, worker.PARENT) if name == "controls" else (QWEN,):
            result[key] = nano24_controls.validate(rows, arms[key], key)
    if identity(rows) != stamp:
        raise ValueError("Changed sources")
    if collect:
        save(PINS, pins)
    if pins != json.loads(PINS.read_text()):
        raise ValueError("Changed controls")
    return result


if __name__ == "__main__":
    read(collect=not PINS.exists())
    print("Verified all four control arms")
