"""Seal the blind prompts and control answers before any Nano 2.7 training."""
import json
from pathlib import Path

from evals import nano18_controls as runner, nano24_controls, nano26_collect as earlier
from evals import nano26_confirmation as repeat, nano26_guard_check as check
from evals import nano27_worker as worker, public, public_worker
from evals.nano12_controls import prompts, protocol, save
from model.nano.tokenizer import BOS, EOS, USER, ASSISTANT, Tokenizer
from model.nano11.sources import digest, normal
from model.nano21.prepare import Filter
from model.nano26 import guarded, lessons, pilot, prepare as prior

CACHE = public.CACHE / "nano27"
PINS = Path(__file__).with_suffix(".json")
PLAN = prior.ROOT / "model/nano27/PLAN.md"
QWEN = earlier.QWEN


def validate(rows):
    if (len(rows) != 200 or len({r["id"] for r in rows}) != 200
            or len({normal(r["prompt"]) for r in rows}) != 200
            or len({r["pair"] for r in rows}) != 100
            or [r["section"] for r in rows] != ["mixed"]*120 + ["language"]*80
            or [r["task"] for r in rows] != ["extraction","calculation"]*60 + ["language"]*80
            or any(a["pair"] != b["pair"] or a["expected"] == b["expected"]
                   for a, b in zip(rows[::2], rows[1::2], strict=True))
            or any(c["suite"] != "instruction" or c["form"] != "literal"
                   or not isinstance(c["expected"], str) or not c["expected"].strip() for c in rows)
            or any(not c["expected"].isascii() or not c["expected"].isdigit() for c in rows[:120])
            or sum(c["expected"] == "unknown" for c in rows[120:]) != 8):
        raise ValueError("Incomplete or nonliteral independent test")


def cases():
    from evals import unseen27
    rows = unseen27.cases()
    validate(rows)
    return rows


def reserve():
    held = prior.protected().exact
    held.update(normal(c["prompt"]) for group in earlier.history.inputs().values() for c in group)
    held.update(normal(c["prompt"]) for c in repeat.confirm26.cases() + check.freshguard26.cases())
    return held


def screen(rows):
    held = reserve()
    pool = prior.read()
    held.update(normal(q) for k in ("control","replay") for _,q,_ in pool[k])
    held.update(normal(q) for _,q,_ in lessons.training())
    tok = Tokenizer()
    for windows in pilot.inputs()[1].values():
        for window in windows:
            parts = []
            for i in window.tolist():
                if i in (BOS, EOS, USER, ASSISTANT):
                    if parts:
                        held.add(normal(tok.decode(parts)))
                        parts.clear()
                else:
                    parts.append(i)
            if parts:
                raise ValueError("Truncated historical input")
    blocked = Filter(held)
    if any(blocked.matches(c["prompt"]) for c in rows):
        raise ValueError("Overlap in independent assessment")
    return dict(count=len(held), digest=public.digest(sorted(held)))


def identity(rows):
    from evals import unseen27, unseen22
    guarded.verify()
    paths = [Path(m.__file__) for m in (unseen27, unseen22, worker, runner, nano24_controls, public)]
    paths += [Path(__file__), PLAN, guarded.PIN, worker.prior.PIN, earlier.PINS,
              repeat.PINS, check.PINS, pilot.INDEX]
    return dict(files=prior.files(paths), tasks=public.digest(rows), procedure=protocol(rows))


def verify():
    """Check fingerprints only. Answer records do not enter the optimizer."""
    pins = json.loads(PINS.read_text())
    if (identity(cases()) != pins["identity"] or set(pins["runs"]) != {"controls",QWEN}
            or any(digest(CACHE/(name+".json")) != value for name,value in pins["runs"].items())):
        raise ValueError("Changed controls or assessment protocol")
    return pins


def read(collect=False):
    rows = cases()
    stamp = identity(rows)
    if collect:
        if PINS.exists():
            raise FileExistsError(PINS)
        CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)
        pins = dict(identity=stamp, exclusions=screen(rows), runs={})
    else:
        pins = verify()
    result = {}
    for name in ("controls", QWEN):
        path = CACHE / (name+".json")
        if collect:
            if not path.exists():
                print("Collecting", name, len(rows), flush=True)
                run = runner.invoke(worker, rows, "controls") if name == "controls" else public.infer(QWEN, prompts(rows))
                save(path, dict(identity=stamp, packet=protocol(rows), run=run))
            pins["runs"][name] = digest(path)
        record = json.loads(public_worker.verified(path, pins["runs"][name]))
        if record["identity"] != stamp or record["packet"] != protocol(rows):
            raise ValueError("Changed inputs")
        if name == QWEN:
            arm = runner.validate(QWEN, record, rows)
            if arm["provenance"] != earlier.controls.read()[QWEN]["provenance"]:
                raise ValueError("Changed Qwen settings")
            result[QWEN] = nano24_controls.validate(rows, arm, name)
        else:
            for k in (worker.BASE,worker.OLD):
                result[k] = nano24_controls.validate(rows, record["run"][k], k)
    if identity(rows) != stamp:
        raise ValueError("Changed control inputs")
    if collect:
        save(PINS, pins)
    return result


if __name__ == "__main__":
    read(not PINS.exists())
    print("Verified all controls")
