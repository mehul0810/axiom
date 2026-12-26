"""Replay the 5,058 protected decisions and grade only paths changed by 2.3."""
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/"src")]

from axiom_resources import Planner, model_session
from evals.nano21_worker import completion
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano21 import runtime as parent

# Launch the same file with -I, keeping graders and reference data out of the worker.
WORKER = __name__ == "__main__" and sys.argv[1:] == ["worker"]
if not WORKER:
    from evals import nano13_retention, nano18_controls as runner, nano21_collect, nano21_language
    from evals import nano22, nano22b_preserved as previous, nano22b_prior, nano23_controls as controls
    from evals import public, public_transfer, public_worker
    from evals.nano12_controls import save
    from model.nano22 import prepare as pilot

    REPORT = Path(__file__).with_suffix(".json")
    PINS = REPORT.with_name("nano23_retention_first.json")
    FIRST = controls.CACHE/"retention-first.json"
    VERDICTS = controls.CACHE/"retention-grades.json"
    SIZES = dict(retention=3992, rephrased=58, previous_dev=768, pilot_dev=240)

ROUTES = ("reading", "writing", "program", "transform")


def cases():
    """Reconstruct the four lists in exactly the order checked in 2.2."""
    proof = json.loads(previous.REPORT.read_text())
    if proof["files"] != previous.evidence() or proof["inherited"] != SIZES or proof["losses"]:
        raise ValueError("Changed 2.2 retention evidence")
    tok = nano.Tokenizer()
    history = next(rows for name, rows in nano21_collect.packets() if name == "retention")
    rows = [dict(prompt=c["prompt"], transfer=c) for c in history[:2200]]
    for c, (_, q, a) in zip(history[2200:], nano13_retention.turns(tok), strict=True):
        if q != c["prompt"]:
            raise ValueError("Changed familiar request")
        rows.append(dict(prompt=q, expected=a))
    _, pairs = nano22b_prior.packets(tok)
    groups = dict(
        retention=rows,
        rephrased=[dict(prompt=q, expected=a) for left, right, a in pairs for q in (left, right)],
        previous_dev=[dict(prompt=q, expected=a, kind=k) for k,q,a in pilot.parent_data()["dev"]],
        pilot_dev=[dict(prompt=r[1], expected=r[2], kind=k, probes=r[3] if k=="program" else None)
                   for k, records in pilot.read()[0]["dev"].items() for r in records],
    )
    if {k:len(v) for k,v in groups.items()} != SIZES:
        raise ValueError("Missing protected cases")
    return [dict(row, group=k, id=f"{k}-{i}") for k,group in groups.items() for i,row in enumerate(group)]


def cap(item):
    return 160 if item["id"].startswith("rephrased-") else 384


def decide(mx, net, tok, item, planner):
    if set(item) != {"id", "prompt"}:
        raise ValueError("Only IDs and prompts may enter inference")
    limit = cap(item)
    ids = nano.prompt_ids(tok, item["prompt"], limit)
    route, value = net.propose(tok.decode(ids[2:-1]))
    row = dict(id=item["id"], route=route, prompt_tokens=len(ids))
    if (route, value) == ("inherit", None):
        return row
    if route not in ROUTES or not isinstance(value, str) or planner(limit).check().max_tokens < limit:
        raise ValueError("Unsupported route or incomplete budget")
    row["before"] = completion(*parent.generate_counted(mx, net.parent, tok, ids, limit))
    encoded = tok.encode(value)
    row["after"] = completion(tok.decode(encoded[:limit]), len(encoded)<limit, min(len(encoded)+1,limit), route)
    return row


def worker(requests):
    from model.nano23 import runtime
    planner, tok = Planner("eco"), nano.Tokenizer()
    rows = []
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = runtime.load()
        for i, item in enumerate(requests):
            if i % 64 == 0:
                planner.before_load()
            rows.append(decide(mx, net, tok, item, planner))
    return rows


def identity(packet):
    from model.nano23 import runtime
    files = [Path(m.__file__) for m in (runtime, parent, runner, nano21_language, nano22,
                                        nano13_retention, nano22b_prior, public_transfer)]
    files.extend([Path(__file__), previous.REPORT, parent.PIN, controls.preserved.trial.PIN,
                  Path(runtime.__file__).with_name("candidate.json")])
    return dict(packet=public.digest(packet), files={str(p.relative_to(public_worker.ROOT)):digest(p) for p in files})


def validate(packet, rows):
    tok = nano.Tokenizer()
    for c, r in zip(packet, rows, strict=True):
        limit = cap(c)
        if r["id"] != c["id"] or r["prompt_tokens"] != len(nano.prompt_ids(tok, c["prompt"], limit)):
            raise ValueError("Changed case order or token count")
        fields = {"id", "route", "prompt_tokens"}
        if r["route"] == "inherit":
            if set(r) != fields:
                raise ValueError("An inherited answer cannot be replaced")
            continue
        if (set(r) != fields | {"before", "after"} or r["route"] not in ROUTES
                or r["before"]["route"] not in ("fallback", "header") or r["after"]["route"] != r["route"]):
            raise ValueError("Missing response or changed direct answer")
        for result in (r["before"], r["after"]):
            n = result["generation_tokens"]
            if (not isinstance(result["answer"], str) or type(n) is not int or not 1 <= n <= limit
                    or result["finish_reason"] not in ("stop","length")
                    or result["finish_reason"] == "length" and n != limit):
                raise ValueError("Invalid response")


def collect():
    if any(p.exists() for p in (PINS, FIRST, VERDICTS, REPORT)):
        raise FileExistsError("Retention collection already started")
    packet = cases()
    pins = identity(packet)
    rows = runner.invoke(sys.modules[__name__], packet, "worker")
    validate(packet, rows)
    if pins != identity(packet):
        raise ValueError("Changed inputs during collection")
    controls.CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)
    save(FIRST, rows)
    save(PINS, dict(identity=pins, first=digest(FIRST)))


def frozen():
    packet = cases()
    pins = json.loads(PINS.read_text())
    if pins["identity"] != identity(packet):
        raise ValueError("Changed references or model")
    rows = json.loads(public_worker.verified(FIRST, pins["first"]))
    validate(packet, rows)
    return packet, rows


def grade(c, result, probes):
    if "transfer" in c:
        return public_transfer.grade(c["transfer"], result["answer"])
    if result["finish_reason"] != "stop":
        return False
    if c.get("kind") != "program":
        return result["answer"] == c["expected"]
    older = c["group"] == "previous_dev"
    tests = probes[c["prompt"]] if older else c["probes"]
    if len(tests) != 10:
        raise ValueError("Incomplete development probes")
    execute = nano21_language.executed if older else nano22.executed
    return execute(result["answer"], c["expected"], tests)


def changed(packet, rows):
    for c,r in zip(packet, rows, strict=True):
        if r["route"] != "inherit":
            yield public.digest([c,r]), c, r


def summarize(packet, rows, verdicts):
    groups = {k:dict(total=n, rerouted=0, gains=0, losses=0) for k,n in SIZES.items()}
    remaining = verdicts.copy()
    for key, c, _ in changed(packet, rows):
        if key not in remaining:
            raise ValueError("Missing verdict")
        before, after = remaining.pop(key)
        if type(before) is not bool or type(after) is not bool:
            raise ValueError("Invalid verdict")
        result = groups[c["group"]]
        result["rerouted"] += 1
        result["gains"] += after and not before
        result["losses"] += before and not after
    if remaining:
        raise ValueError("Unused verdict")
    totals = {k:sum(v[k] for v in groups.values()) for k in ("total","rerouted","gains","losses")}
    return dict(**totals, groups=groups, first=digest(PINS), verdicts=digest(VERDICTS))


def grade_once():
    if VERDICTS.exists() or REPORT.exists():
        raise FileExistsError("Do not execute previous submissions again")
    packet, rows = frozen()
    pins = identity(packet)
    probes = {}
    if any(c["group"]=="previous_dev" and c.get("kind")=="program" for _,c,_ in changed(packet, rows)):
        probes = nano21_language.development(pilot.parent_data()["dev"])
    verdicts = {k:[grade(c,r[arm],probes) for arm in ("before","after")] for k,c,r in changed(packet, rows)}
    if pins != identity(packet):
        raise ValueError("Changed inputs during grading")
    save(VERDICTS, verdicts)
    save(REPORT, summarize(packet, rows, verdicts))


def read():
    record = json.loads(REPORT.read_text())
    packet, rows = frozen()
    verdicts = json.loads(public_worker.verified(VERDICTS, record["verdicts"]))
    if summarize(packet, rows, verdicts) != record:
        raise ValueError("Changed retention totals")
    return record


if __name__ == "__main__":
    if WORKER:
        json.dump(worker(json.load(sys.stdin)), sys.stdout)
    elif sys.argv[1:] == ["collect"]:
        collect()
    elif sys.argv[1:] in ([], ["grade"]):
        if sys.argv[1:]:
            grade_once()
        print(json.dumps(read(), indent=2))
    else:
        raise SystemExit("Expected collect, grade or no arguments to recount")
