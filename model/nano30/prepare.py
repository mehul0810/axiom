"""Deterministic admission and separate access paths for optimizer and evaluation data."""
from collections import Counter
import json
from pathlib import Path
from random import Random

from evals import public, reading_cases as reading
from evals.nano12_controls import save
from model.nano.data import BASE, ROOT
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest, normal
from model.nano21.prepare import Filter
from model.nano29 import prepare as prior
from model.nano_lab import reading_pairs
from . import exercises

HERE = Path(__file__).parent
RUN = BASE / "experiment30"
PIN = HERE / "data.json"
PLAN = HERE / "PLAN.md"
SEED = 3010


def reading_lessons(turns):
    """Preserve complete question and passage text. Only reframe unambiguous one-word turns."""
    single, other, seen = [], [], set()
    for _, rows in reading_pairs.contrasts(turns):
        (q, a), (s, b) = rows[::2]
        if a.isalpha() and b.isalpha():
            same = [p for p in q.splitlines() if a in p and b in p and p in s.splitlines()]
            questions = [[t for t in v.splitlines() if t.endswith("?")] for v in (q, s)]
            if (len(same) != 1 or len(same[0].split()) < 12 or any(len(x) != 1 for x in questions)):
                continue
            q, s = (reading.prompt(same[0], x[0]) for x in questions)
            target = single
        else:
            target = other
        names = {normal(q), normal(s)}
        if len(names) != 2 or names & seen:
            continue
        seen.update(names)
        target.append([("reading", q, " "+a), ("reading", s, " "+b)])
    rng = Random(SEED)
    return rng.sample(single, 256) + rng.sample(other, 256)


def lessons():
    data = prior.read()
    pairs = reading_lessons(data["train_language"])
    rows = [row for group in pairs for row in group]
    rows.extend(exercises.training())
    rng, tok = Random(SEED+1), Tokenizer()
    for key, n in (("replay", 384), ("arithmetic", 128)):
        candidates = [(key, q, a) for _, q, a in data[key]
                      if len(tok.encode(q))+len(tok.encode(a)) <= 180 and len(tok.encode(a)) <= 64]
        rows.extend(rng.sample(candidates, n))
    if len(rows) != 2048 or len({normal(q) for _, q, _ in rows}) != len(rows):
        raise ValueError("Missing or duplicate training prompt")
    return rows


def development():
    from evals import reading_dev
    data = prior.read()
    rng = Random(SEED+2)
    controls = dict(code=rng.sample(data["code_dev"], 48),
                    arithmetic=rng.sample([r for r in data["dev"] if r[0]=="compute"], 48),
                    retention=rng.sample(data["guard"], 96))
    dev = [r for pair in reading_dev.pairs() for r in reading.pair(pair)]
    return dev, controls


def held():
    from evals import nano30_blind
    rows = [r for pair in nano30_blind.pairs() for r in reading.pair(pair)]
    if (len(rows) != 80 or len({normal(r["prompt"]) for r in rows}) != 80
            or Counter(r["position"] for r in rows) != {i:20 for i in range(4)}
            or Counter((r["skill"], r["change"]) for r in rows)
            != {(k,c):10 for k in reading.SKILLS for c in ("facts","question")}):
        raise ValueError("Invalid blind split")
    return rows, exercises.held()


def sources():
    paths = [Path(__file__), PLAN, prior.PIN, reading.PIN, Path(reading_pairs.__file__),
             Path(exercises.__file__), Path(reading.__file__), ROOT/"model/nano20/verify_code.py",
             ROOT/"evals/nano30_blind.py", ROOT/"evals/reading_dev.py", ROOT/"evals/reading_blind.py",
             ROOT/"model/nano/tokenizer.py", ROOT/"model/nano/vocab.json", ROOT/"model/nano29/prepare.py"]
    return prior.prior.prior.old.files(paths)


def screen(rows, blind, tasks):
    old = reading.read()
    # The fixed response instruction is common to all reading packets.
    # Compare content before that suffix so shared boilerplate cannot mask real overlap.
    content = lambda q: q.split("\n"+reading.INSTRUCTION)[0]
    previous = {normal(c["prompt"]) for c in reading.prior.repeat.original.packets()[1]+reading.prior.cases()}
    previous.update(normal(content(r["prompt"])) for g in old.values() for r in g)
    previous.update(normal(r["passage"]) for g in old.values() for r in g)
    history = Filter(previous)
    if any(history.matches(content(q)) for _, q, _ in rows):
        raise ValueError("Training prompt overlaps a previous evaluation")
    if any(history.matches(content(r["prompt"])) for r in blind+tasks):
        raise ValueError("Repeated assessment")
    train = Filter({normal(t) for _, q, a in rows for t in (content(q), a)})
    if (any(train.matches(content(r["prompt"])) for r in blind+tasks)
            or any(train.matches(r["passage"]) for r in blind)
            or any(train.matches(r["expected"]) for r in tasks if r["suite"]=="code")):
        raise ValueError("Overlap with new evaluation")
    prior_checks = reading.screen({"dev": [], "blind": blind})
    return dict(previous=public.digest(sorted(previous)), history=prior_checks)


def training():
    record = json.loads(PIN.read_text())
    rows = lessons()
    if record["sources"] != sources() or record["train"] != public.digest(rows):
        raise ValueError("Training inputs changed")
    return rows


def freeze():
    stamp = sources()
    rows = lessons()
    dev = development()
    blind, tasks = held()
    result = dict(sources=stamp, train=public.digest(rows), development=public.digest(dev),
                  held=public.digest([blind,tasks]), groups=dict(Counter(k for k, _, _ in rows)),
                  screens=screen(rows, blind, tasks), checks=exercises.verify())
    if stamp != sources():
        raise ValueError("Inputs changed during admission")
    if not PIN.exists():
        save(PIN, result)
    if json.loads(PIN.read_text()) != result:
        raise ValueError("Cannot change frozen curriculum")
    print(result["groups"], result["checks"])


if __name__ == "__main__":
    freeze()
