"""Freeze every 2.3 routing decision and changed first answer before grading."""
import json
from pathlib import Path

from evals import nano18_controls as runner, nano22b_collect as prior, nano22b_grades
from evals import nano23_controls as controls, nano23_worker as worker, public_worker
from evals.nano12_controls import save
from model.nano import __main__ as nano
from model.nano11.sources import digest

HERE = Path(__file__).parent
PINS = HERE/"nano23_first.json"
FIRST = controls.CACHE/"first.json"
KEY = worker.KEY


def packets():
    groups = dict(prior.packets(), independent=controls.packet())
    if {k:len(v) for k,v in groups.items()} != dict(nano22b_grades.SIZES, independent=40):
        raise ValueError("Incomplete assessment")
    if any(len({c["id"] for c in cases}) != len(cases) for cases in groups.values()):
        raise ValueError("Duplicate IDs within assessment")
    return groups


def identity(groups):
    from model.nano23 import runtime
    runtime.verify()
    controls.read()
    # Reuse previous protocol, test and source digests for all packets, including the new one.
    frozen = prior.identity(groups)
    paths = [Path(__file__), Path(worker.__file__), Path(runtime.__file__), runtime.PIN,
             controls.PINS, Path(controls.__file__), HERE/"unseen23.py", HERE/"nano23_grades.py",
             prior.PINS, Path(prior.__file__), HERE/"nano22b_preserved.json", HERE/"nano22b_decision.json",
             HERE/"nano22b.py", HERE/"nano22b_preserved.py", nano22b_grades.REPORT, nano22b_grades.GRADES]
    frozen["candidate"] = {str(p.relative_to(public_worker.ROOT)):digest(p) for p in paths}
    return frozen


def validate(groups, run):
    if run["model"] != KEY or len(run["cases"]) != sum(map(len, groups.values())):
        raise ValueError("Missing or unexpected responses")
    tok = nano.Tokenizer()
    rows = iter(run["cases"])
    actions = {}
    for name,cases in groups.items():
        actions[name] = []
        for case in cases:
            row = next(rows)
            fields = {"id", "route", "prompt_tokens"}
            cap = public_worker.CAP
            if row.get("route") != "inherit":
                fields.update(("answer", "finish_reason", "generation_tokens"))
            if set(row) != fields:
                raise ValueError("Unexpected response fields")
            if (row["id"] != case["id"] or type(row["prompt_tokens"]) is not int
                    or row["prompt_tokens"] != len(nano.prompt_ids(tok, case["prompt"], cap))):
                raise ValueError("Prompt mismatch")
            if row["route"] != "inherit":
                count = row["generation_tokens"]
                if (row["route"] not in worker.ROUTES or not isinstance(row["answer"], str)
                        or type(count) is not int or not 1 <= count <= cap
                        or row["finish_reason"] not in ("stop", "length")
                        or row["finish_reason"] == "length" and count != cap):
                    raise ValueError("Invalid first answer")
            actions[name].append(row)
    return actions


def decode(groups, pins):
    saved = json.loads(public_worker.verified(FIRST, pins["sha256"]))
    if saved["identity"] != pins["identity"]:
        raise ValueError("Stale first responses")
    return validate(groups, saved["run"])


def read():
    groups = packets()
    pins = json.loads(PINS.read_text())
    if pins["identity"] != identity(groups):
        raise ValueError("Changed assessment inputs or model")
    return groups, decode(groups, pins)


def main():
    if PINS.exists():
        read()
        return
    groups = packets()
    pins = dict(identity=identity(groups))
    if not FIRST.exists():
        cases = [case for packet in groups.values() for case in packet]
        run = runner.invoke(worker, cases)
        save(FIRST, dict(identity=pins["identity"], run=run))
    pins["sha256"] = digest(FIRST)
    decode(groups, pins)
    if pins["identity"] != identity(packets()):
        raise ValueError("Assessment inputs changed during collection")
    save(PINS, pins)


if __name__ == "__main__":
    main()
