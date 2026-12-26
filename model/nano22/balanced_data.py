"""Prepare an isolated 2.2 run. No prompts, answers or weights from external models."""
from collections import Counter
import json
from pathlib import Path
import tempfile

from evals import nano22b_controls as controls
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest, normal
from model.nano16.prepare import shape
from model.nano20 import verify_code
from model.nano21 import coding, code_data
from . import balanced_instructions as writing, balanced_programs as programs, prepare as pilot
from . import train as original

RUN = pilot.BASE / "experiment22b"
DATA = RUN / "data"
ARMS = ("repeat", "balanced")


def sources():
    paths = [Path(m.__file__) for m in (writing, programs, coding, code_data, controls)]
    paths += [Path(__file__), original.PIN, controls.PINS, pilot.HERE / "BALANCED.md"]
    paths += [pilot.ROOT / "model" / name for name in (
        "nano20/programs.py", "nano20/code_data.py", "nano19/code_data.py", "nano19/composer.py",
        "nano16/prepare.py", "nano11/prepare.py", "nano21/reserve.py")]
    return {**pilot.sources(), **{str(p.relative_to(pilot.ROOT)): digest(p) for p in paths}}


def compatible(rows, *, require_route):
    counts = Counter()
    for _, q, answer, *_ in rows:
        header = answer.splitlines()[0]
        if not coding.valid(answer, header):
            raise ValueError("Unsupported reference function")
        counts["valid"] += 1
        if require_route:
            route = coding.propose(q)
            if route not in (("header", header), ("program", answer)):
                raise ValueError("Cannot recover the supervised signature from the prompt")
            counts[route[0]] += 1
    return dict(counts)


def select():
    parent = pilot.parent_data()
    prior, meta = pilot.read()
    if meta != json.loads(original.PIN.read_text())["data"]:
        raise ValueError("Changed control material")
    repeat = prior["arms"]["repeat"]
    protected = pilot.reserve(parent)
    fixed = {normal(row[1]) for rows in prior["dev"].values() for row in rows}
    fresh = {normal(c["prompt"]) for c in controls.packet()}
    existing = pilot.previous.Filter(protected.exact | fixed)
    if any(existing.matches(q) for q in fresh):
        raise ValueError("Independent packet overlaps protected material")
    held = pilot.previous.Filter(protected.exact | fixed | fresh)
    dev = dict(instruction=prior["dev"]["instruction"], program=programs.development())
    if len(dev["program"]) != 120 or any(held.matches(r[1]) for r in dev["program"]):
        raise ValueError("Contaminated or incomplete development split")
    blocked = {shape(row[1]) for row in dev["program"]}
    seen = {shape(q) for _, rows in parent["stages"] for _,q,_ in rows}
    if blocked & seen:
        raise ValueError("Development request seen by parent")
    for kind, rows in repeat.items():
        units = pilot.eligible(rows, kind, held, blocked)
        if sum(map(len, units)) != len(rows):
            raise ValueError("Control conflicts with new holdout")
    code = programs.training()
    balanced = dict(earlier=repeat["earlier"])
    for i, (kind, rows) in enumerate((("instruction", writing.training()), ("program", code))):
        units = pilot.eligible([r[:3] for r in rows], kind, held, blocked | seen)
        selected = pilot.exact(units, pilot.BUDGET[kind], Tokenizer(), 2201+i)
        if len({r[0] for r in selected}) < 10 or len({r[2] for r in selected}) != len(selected):
            raise ValueError("Insufficient distinct verified " + kind + " examples")
        balanced[kind] = selected
    data = dict(arms=dict(repeat=repeat, balanced=balanced), dev=dev)
    return data, code + dev["program"], len(held.exact)


def inspect(data):
    tok = Tokenizer()
    arms, dev = data["arms"], data["dev"]
    if set(arms) != set(ARMS) or arms["repeat"]["earlier"] != arms["balanced"]["earlier"]:
        raise ValueError("Mismatched rehearsal")
    if {k: len(rows) for k,rows in dev.items()} != dict(instruction=120, program=120):
        raise ValueError("Incomplete development records")
    quality = {"development": compatible(dev["program"], require_route=True)}
    summary = {}
    for name, groups in arms.items():
        pilot.validate(groups, dev, tok)
        summary[name] = pilot.summarize(groups, tok)
        quality[name] = compatible(groups["program"], require_route=name=="balanced")
    for row in arms["balanced"]["instruction"]:
        writing.verify(*row)
    return dict(summary=summary, compatibility=quality)


def read():
    manifest = json.loads((DATA/"manifest.json").read_text())
    if manifest["sources"] != sources() or manifest["records"] != digest(DATA/"records.json"):
        raise ValueError("Training inputs or screening changed")
    return json.loads((DATA/"records.json").read_text()), manifest


def main():
    RUN.mkdir(exist_ok=True)
    if DATA.exists():
        raise FileExistsError(DATA)
    start = sources()
    data, code, reserved = select()
    meta = inspect(data)
    compatible(code, require_route=True)
    # The old control was already sandboxed. Recreate the exact selected
    # functions and match both fields before checking their original probes.
    held = pilot.previous.Filter(pilot.corpus.screen().exact | pilot.earlier.reserve().exact)
    train, validation, tests = code_data.build(held)
    index = {q: (a, t) for (q,a), (ref,t) in zip(train+validation, tests, strict=True) if a == ref}
    control = []
    for _, q, answer in data["arms"]["repeat"]["program"]:
        if q not in index or index[q][0] != answer:
            raise ValueError("Unrecognized reference")
        control.append(index[q])
    checks = dict(programs=verify_code.check([(a,t) for _,_,a,t in code]),
                  repeat=verify_code.check(control))
    if sources() != start:
        raise ValueError("Preparation changed")
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        path = Path(tmp)/"prepared"
        path.mkdir()
        file = path/"records.json"
        file.write_text(json.dumps(data, allow_nan=False))
        meta.update(sources=start, records=digest(file), reserved=reserved, checks=checks)
        (path/"manifest.json").write_text(json.dumps(meta, sort_keys=True, indent=2))
        path.rename(DATA)
    print(read()[1]["compatibility"], checks)


if __name__ == "__main__":
    main()
