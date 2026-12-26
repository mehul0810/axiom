"""Pin exact prompts, graders and first responses before any 2.2 grading."""
import json
from pathlib import Path

from evals import nano18_controls as runner, nano19, nano21_collect as previous, nano21_worker
from evals import nano22_collect as pilot, nano22_controls as old, nano22b_controls as controls
from evals import nano22b_worker as worker, public_worker
from evals.nano12_controls import protocol, save
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano22 import balanced_data as data, balanced_train as train

HERE = Path(__file__).parent
PINS = HERE/"nano22b_first.json"
KEY, RAW, REPEAT = worker.KEY, worker.RAW, worker.REPEAT
PARENT, BASE = nano21_worker.KEY, nano21_worker.BASE
DEV = pilot.DEV
FILES = ("parent-dev.json", "first.json")


def packets():
    dev = data.read()[0]["dev"]
    for key in DEV:
        yield key, [dict(id=f"{key}-{i}", suite=key, prompt=r[1], expected=r[2],
                         probes=r[3] if key=="dev-program" else None)
                    for i, r in enumerate(dev[key[4:]])]
    yield "blind", controls.packet()
    yield "pilot", old.packet()
    for name, cases in previous.packets():
        if name != "retention":
            yield name, cases


def identity(groups):
    frozen = pilot.identity(groups)
    extras = [Path(__file__), Path(worker.__file__), Path(worker.trial.__file__), train.PIN,
              controls.PINS, pilot.PINS, HERE/"nano22b_grades.py", HERE/"nano22_results.json",
              HERE/"nano22_sandbox.json", HERE/"unseen22b.py", HERE/"nano22b_controls.py",
              HERE/"nano22_collect.py", HERE/"nano21_collect.py", HERE/"nano21_worker.py",
              HERE/"nano11_gate.py", HERE/"nano18_controls.py"]
    frozen["balanced"] = {str(path.relative_to(HERE.parent)): digest(path) for path in extras}
    return frozen


def validate_routes(parent, new):
    for before, after in zip(parent, new, strict=True):
        if before["id"] != after["id"] or before["prompt_tokens"] != after["prompt_tokens"]:
            raise ValueError("Prompt mismatch")
        if before["route"] == "header":
            if after["route"] not in ("header","phrases"):
                raise ValueError("Unexpected header decision")
        elif any(before[k] != after[k] for k in ("route","answer","finish_reason","generation_tokens")):
            raise ValueError("Non-header response changed")


def decode(groups, fit, pins):
    records = []
    for name in FILES:
        record = json.loads(public_worker.verified(controls.CACHE/name, pins[name]))
        if record["identity"] != pins["identity"]:
            raise ValueError("Changed first-answer identity")
        records.append(record["record"])
    parent, result = records
    cases = [r for rows in groups.values() for r in rows]
    dev = [r for key in DEV for r in groups[key]]
    pin = nano21_worker.checked()
    devrows = previous.validate("development", dev, parent, pin)
    if result["fits"] != digest(train.PIN) or set(result["runs"]) != {KEY, RAW, REPEAT}:
        raise ValueError("Missing model or changed checkpoint")
    tok = nano.Tokenizer()
    for model, rows in result["runs"].items():
        for case, row in zip(cases, rows, strict=True):
            n = row["generation_tokens"]
            routes = (*nano21_worker.runtime.ROUTES,"phrases") if model == KEY else ("language",)
            if (row["id"] != case["id"] or row["route"] not in routes or not isinstance(row["answer"], str)
                    or row["prompt_tokens"] != len(nano.prompt_ids(tok, case["prompt"], public_worker.CAP))
                    or row["finish_reason"] not in ("stop","length") or not 1 <= n <= public_worker.CAP
                    or row["finish_reason"] == "length" and n != public_worker.CAP):
                raise ValueError("Incorrect first response")
    if fit["identity"]["parent"] != pin["weights"]:
        raise ValueError("Wrong parent")
    runs = {}
    start = 0
    for name, packet in groups.items():
        end = start + len(packet)
        arms = [dict(model=k, cases=result["runs"][k][start:end]) for k in (KEY, RAW, REPEAT)]
        if name in DEV:
            parent_rows = [nano19.unpack(k, devrows[start:end]) for k in (PARENT, BASE)]
            prior = parent_rows[0]
            arms.extend(parent_rows)
        elif name in ("blind", "pilot"):
            prior = (controls if name == "blind" else old).read()[0]
        else:
            prior = nano19.unpack(PARENT, previous.read(name, packet, pin))
        validate_routes(prior["cases"], arms[0]["cases"])
        runs[name] = arms
        start = end
    return runs


def runs():
    groups = dict(packets())
    pins = json.loads(PINS.read_text())
    if pins["identity"] != identity(groups):
        raise ValueError("Changed protocols or sources")
    return groups, decode(groups, train.audit(), pins)


def main():
    if PINS.exists():
        runs()
        return
    groups = dict(packets())
    fit = train.audit()
    pins = dict(identity=identity(groups))
    for name in FILES:
        path = controls.CACHE/name
        if not path.exists():
            if name == FILES[0]:
                cases = [r for k in DEV for r in groups[k]]
                record = dict(packet=protocol(cases), **runner.invoke(nano21_worker, cases, "both"))
            else:
                cases = [r for rows in groups.values() for r in rows]
                record = runner.invoke(worker, cases)
            save(path, dict(identity=pins["identity"], record=record))
        pins[name] = digest(path)
    decode(groups, fit, pins)
    if pins["identity"] != identity(dict(packets())) or fit != train.audit():
        raise ValueError("Changed inputs")
    save(PINS, pins)


if __name__ == "__main__":
    main()
