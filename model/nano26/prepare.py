"""Rebuild the screened contrasts by index. Keep controls out of optimizer inputs."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from evals import nano26_controls as controls, public
from evals.nano12_controls import save
from model.nano.data import BASE, ROOT
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest, normal
from model.nano21.prepare import Filter
from model.nano25 import prepare as prior, train as control
from model.nano_lab import budget
from . import development, lessons

HERE = Path(__file__).parent
RUN = BASE / "experiment26"
DATA = RUN / "reading.json"
REVIEW = HERE / "review.json"
N = 4032
TARGET = 15997


def files(paths):
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def sources():
    pins = json.loads(controls.PINS.read_text())
    if (pins["identity"] != controls.identity(controls.cases())
            or set(pins["runs"]) != {"controls", controls.QWEN}
            or any(digest(controls.CACHE / (name + ".json")) != sha
                   for name, sha in pins["runs"].items())):
        raise ValueError("Sealed evaluation or controls changed")
    paths = [Path(m.__file__) for m in (lessons, development, prior, budget, controls)]
    return files(paths + [Path(__file__), REVIEW, HERE / "QUALITY.md", controls.PINS, controls.PLAN, control.PIN])


def protected():
    held = controls.reserve()
    dev = development.development()
    if any(held.matches(q) for _, q, _ in dev):
        raise ValueError("Development overlaps earlier or reserved material")
    return Filter(held.exact | {normal(q) for _, q, _ in dev})


def contrasts(rows, held):
    """Keep both questions or neither. Reject contradictory or unsupported targets."""
    seen = set()
    pool = []
    for i in range(0, len(rows), 2):
        first, second = rows[i:i+2]
        if first[0] != second[0] or first[-1] == second[-1]:
            raise ValueError("Invalid training contrast")
        for _, q, a in (first, second):
            if normal(q) in seen or not a.strip() or (a == "unknown" and "unknown" not in q.casefold()
                    or a != "unknown" and q.count(a) != 1):
                raise ValueError("Repeated or ambiguous training row")
            seen.add(normal(q))
        if not any(held.matches(s) for row in (first, second) for s in row[1:]):
            pool.append(i)
    accepted = set(pool)
    return [i for i in range(0, len(rows), 4) if i in accepted and i+2 in accepted]


def select(rows, indices, tok, *, n=N, targets=TARGET):
    """Stratify by family, then swap within a family to match the answer budget."""
    if n % 4 or len(indices)*4 < n:
        raise ValueError("Insufficient complete pairs")
    rng = Random(2601)
    costs = {i: sum(len(tok.encode(r[2])) + 1 for r in rows[i:i+4]) for i in indices}
    groups = defaultdict(list)
    for i in indices:
        groups[rows[i][0]].append(i)
    for group in groups.values():
        rng.shuffle(group)
    chosen = []
    while len(chosen) < n//4:
        for group in groups.values():
            if group and len(chosen) < n//4:
                chosen.append(group.pop())
    rng.shuffle(chosen)
    remaining = targets - sum(costs[i] for i in chosen)
    # Only take exchanges that strictly reduce the residual.
    for j, i in enumerate(chosen):
        if not remaining:
            break
        group = groups[rows[i][0]]
        if group:
            other = min(group, key=lambda k: abs(remaining + costs[i] - costs[k]))
            error = remaining + costs[i] - costs[other]
            if abs(error) < abs(remaining):
                group.remove(other)
                chosen[j] = other
                remaining = error
    if remaining or len(set(chosen)) != n//4:
        raise ValueError(f"Could not match whole-pair target budget, residual {remaining}")
    return [k for i in chosen for k in range(i, i+4)]


def build():
    current = sources()
    review = json.loads(REVIEW.read_text())
    if not review["accepted"] or review["source"] != digest(Path(lessons.__file__)):
        raise ValueError("Training review missing or stale")
    held = protected()
    pool, _ = prior.read()
    for key in ("reading", "replay"):
        if any(held.matches(v) for row in pool[key] for v in row[1:]):
            raise ValueError("Control overlaps reserve " + key)
    additional = Filter(held.exact | {normal(q) for k in ("reading","replay") for _,q,_ in pool[k]})
    rows = lessons.training()
    content = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
    if sha256(content).hexdigest() != review["rows_sha256_compact_utf8"]:
        raise ValueError("Rendered lessons changed after review")
    eligible = contrasts(rows, additional)
    selection = select(rows, eligible, Tokenizer())
    reading = [rows[i] for i in selection]
    summary = prior.inventory(dict(reading=reading, replay=pool["replay"],
                                   guard=pool["guard"], dev=development.development()))
    if (summary["reading"]["targets"] != TARGET or summary["replay"]["targets"] != 53712
            or summary["reading"]["unknown"] < 200 or len(summary["reading"]["families"]) < 6):
        raise ValueError("Insufficient diversity or changed budgets")
    return dict(indices=selection, sources=current, generated=len(rows), eligible=4*len(eligible),
                inventory=summary, sha256=public.digest(reading))


def read():
    spec = json.loads(DATA.read_text())
    if spec["sources"] != sources():
        raise ValueError("Changed data sources")
    rows = lessons.training()
    incoming = [rows[i] for i in spec["indices"]]
    if public.digest(incoming) != spec["sha256"] or len(incoming) != N:
        raise ValueError("Changed training subset")
    historical = prior.read()[0]
    return dict(diverse=incoming, control=historical["reading"], replay=historical["replay"],
                dev=development.development(), guard=historical["guard"])


if __name__ == "__main__":
    RUN.mkdir(mode=0o700, exist_ok=True)
    if DATA.exists():
        raise FileExistsError(DATA)
    result = build()
    if result["sources"] != sources():
        raise ValueError("Inputs changed during preparation")
    save(DATA, result)
    print("Eligible", result["eligible"], "of", result["generated"])
    print("Reading", result["inventory"]["reading"])
