"""Build two non-overlapping stages of screened, complete training records."""
from collections import Counter
import json
from pathlib import Path
from random import Random
import tempfile

from model.nano.tokenizer import ASSISTANT, Tokenizer
from model.nano11.sources import digest, normal
from model.nano12 import prepare as replay
from model.nano17.prepare import Exclusions
from model.nano20 import corpus, prepare as old, verify_code
from model.nano_lab.encoding import encode_pairs
from . import code_data, instructions, prose as quality, reserve, train

DATA = train.RUN/"curated"
GROUPS = dict(program=25, instruction=20, tool=5, reasoning=5, earlier=15)


class Filter(Exclusions):
    def matches(self, text):
        return reserve.reviewed(text) or super().matches(text)


def sources():
    scripts = [Path(mod.__file__) for mod in (code_data, instructions, quality, reserve, verify_code, replay)]
    scripts.extend([Path(__file__), corpus.HERE/"code_data.py", corpus.HERE/"programs.py",
                    corpus.HERE/"candidate.json", train.HERE.parents[1]/"axiom_tools.py"])
    return {**old.sources(), **{str(f.relative_to(train.HERE.parents[1])): digest(f) for f in scripts}}


def ledger(held, dev):
    """Counterfactual inventory changes with independently checked balances."""
    rng = Random(21402 if dev else 21401)
    records = []
    names = ("towels lamps gloves stools maps" if dev else
             "cups rolls pins hooks blocks tickets brushes tiles parts packs books").split()
    seen = set()
    for _ in range(5000):
        item = rng.choice(names)
        trays, per, change = rng.randint(2,18), rng.randint(6,40), rng.randint(1,10)
        stock = trays*per
        used = rng.randint(1, stock-change-1)
        start = (f"We had {trays} groups of {per} {item} apiece and gave away {used} {item}." if dev
                 else rng.choice((f"There are {trays} crates of {per} {item} each. We sell {used} {item}.",
                                  f"A shop stocks {trays} sets of {per} {item}. Customers take {used} {item}.",
                                  f"Start with {trays} boxes, each holding {per} {item}. Remove {used} {item}.")))
        pair = []
        for sign, verb in (("+", "receive"), ("-", "lose")):
            q = f"{start} We then {verb} {change} {item}. Show the calculation and final count."
            left = stock-used
            total = left+(change if sign=="+" else -change)
            if total != sum([per]*trays) - sum([used, -change if sign=="+" else change]):
                raise ValueError("Invalid balance")
            a = f"{trays} × {per} = {stock}. {stock} - {used} = {left}. {left} {sign} {change} = {total} {item}."
            pair.append(("reasoning", q, a))
        if any(normal(q) in seen or held.matches(q) or held.matches(a) for _, q, a in pair):
            continue
        seen.update(normal(q) for _, q, _ in pair)
        records.extend(pair)
        if len(records) == (64 if dev else 4400):
            return records
    raise ValueError("Insufficient checked reasoning pairs")


def rehearsal(held, seen):
    counts = Counter()
    training, dev = [], []
    for kind, q, a in replay.load():
        if held.matches(q) or normal(q) in seen:
            continue
        seen.add(normal(q))
        (dev if kind in old.QUOTAS and counts[kind] < 64 else training).append(("earlier", q, a))
        counts[kind] += 1
    if any(counts[k] < 65 for k in old.QUOTAS):
        raise ValueError("Missing replay category")
    return training, dev


def units(records, size):
    if len(records) % size:
        raise ValueError("Incomplete pair")
    return [records[i:i+size] for i in range(0,len(records),size)]


def select(pool, budget, cost):
    """Consume intact units once. Cover any small residual with intact prose."""
    chosen = []
    remaining = budget
    while pool and remaining > 0:
        unit = pool[-1]
        n = cost(unit)
        if n > remaining:
            break
        chosen.extend(pool.pop())
        remaining -= n
    if remaining > 1024 or not chosen:
        raise ValueError(f"Insufficient material for {budget} targets, short by {remaining}")
    return chosen


def fill(pool, budget, sizes):
    result = []
    while budget > 500 and pool:
        i = pool.pop()
        result.append(i)
        budget -= sizes[i]
    if budget < 0 or budget > 500:
        raise ValueError("Not enough suitable prose for a whole-paragraph fill")
    # Solve only the last 500 tokens, using each remaining paragraph once.
    # A 4-paragraph limit can reject reachable totals on the stricter pool.
    choices = {0: ()}
    for i in reversed(pool):
        for used, ids in list(choices.items()):
            total = used+sizes[i]
            if total <= budget:
                choices.setdefault(total, ids+(i,))
        if budget in choices:
            for k in choices[budget]:
                pool.remove(k)
            return result+list(choices[budget])
    raise ValueError("Could not fill exact target count with whole articles")


def assemble():
    tok = Tokenizer()
    prose, _, spec = corpus.load()
    held = Filter(corpus.screen().exact | train.reserve().exact)
    pool = [i for i,row in enumerate(prose) if not held.matches(tok.decode(row[1:-1].tolist()))]
    sizes = [len(row)-1 for row in prose]
    training, dev, checks = code_data.build(held)
    if ([a for q,a in training+dev] != [a for a,tests in checks]
            or len(dev)!=128 or not training):
        raise ValueError("Unaligned program verification")
    proof = [verify_code.check(part) for part in (checks[i:i+6000] for i in range(0,len(checks),6000))]
    print("Sandbox checks", sum(p["checks"] for p in proof), flush=True)
    prepared, validation = instructions.build(held)
    prepared.extend(("program",q,a) for q,a in training)
    validation.extend(("program",q,a) for q,a in dev)
    prepared.extend(ledger(held, False))
    validation.extend(ledger(held, True))
    prior, protection = rehearsal(held, {normal(q) for _,q,_ in validation+prepared})
    prepared.extend(prior)
    validation.extend(protection)
    seen = set()
    for kind,q,a in validation+prepared:
        if normal(q) in seen or held.matches(q) or not a.strip():
            raise ValueError(f"Invalid or duplicate {kind} example")
        seen.add(normal(q))
    rng = Random(21931)
    rng.shuffle(pool)
    # Filter after shuffling to keep the supervised draw independent of
    # how many articles pass the extra quality check.
    accepted = set(quality.approved(tok))
    pool = [i for i in pool if i in accepted]
    provenance = dict(passages=len(pool),targets=sum(sizes[i] for i in pool))
    if provenance["targets"] < sum(train.BUDGET)*.30:
        raise ValueError("Insufficient independent prose")
    lengths = {q:len(tok.encode(a))+1 for _,q,a in prepared}
    subgroups = {}
    for kind in GROUPS:
        subgroups[kind] = units([row for row in prepared if row[0]==kind], 1 if kind=="earlier" else 2)
        rng.shuffle(subgroups[kind])
    stages, summary = [], []
    for budget in train.BUDGET:
        chosen = []
        counts = Counter()
        for kind, pct in GROUPS.items():
            turns = select(subgroups[kind], budget*pct//100, lambda u:sum(lengths[q] for _,q,_ in u))
            counts[kind] = sum(lengths[q] for _,q,_ in turns)
            chosen.extend(turns)
        counts["prose"] = budget - sum(counts.values())
        indices = fill(pool,counts["prose"],sizes)
        stages.append([indices,chosen])
        summary.append(dict(targets=dict(counts), turns=len(chosen), passages=len(indices)))
    return dict(stages=stages,dev=validation), dict(stages=summary, checks=proof, prose_pool=provenance,
        reserved=len(held.exact), corpus=spec["files"], validation=dict(Counter(k for k,q,a in validation)))


def decode(records, prose):
    tok = Tokenizer()
    seen, indices, stages = set(), set(), []
    approved = set(quality.approved(tok))
    for (ids, turns), budget in zip(records["stages"], train.BUDGET, strict=True):
        if any(type(i)!=int or not 0<=i<len(prose) for i in ids) or len(set(ids))!=len(ids) or indices.intersection(ids):
            raise ValueError("Invalid article assignment")
        if not approved.issuperset(ids):
            raise ValueError("Unapproved prose")
        indices.update(ids)
        prompts = {normal(q) for _,q,_ in turns}
        if len(prompts)!=len(turns) or seen & prompts:
            raise ValueError("Repeated training turn")
        seen.update(prompts)
        rows = list(encode_pairs(tok, ((q,a) for k,q,a in turns)))
        actual = sum(len(prose[i])-1 for i in ids)+sum(len(r)-r.tolist().index(ASSISTANT)-1 for r in rows)
        if actual!=budget or max(map(len,rows))>512:
            raise ValueError("Wrong target budget or context")
        stages.append(([prose[i] for i in ids], rows))
    if any(normal(q) in seen for k,q,a in records["dev"]):
        raise ValueError("Development contamination")
    return stages


def read():
    meta = json.loads((DATA/"manifest.json").read_text())
    if meta["sources"]!=sources() or meta["file"]!=digest(DATA/"lessons.json"):
        raise ValueError("Changed curriculum or source")
    return json.loads((DATA/"lessons.json").read_text()), meta


def load():
    records, meta = read()
    prose, _, spec = corpus.load()
    if meta["corpus"]!=spec["files"]:
        raise ValueError("Article pool changed")
    return decode(records, prose), digest(DATA/"manifest.json")


def main():
    if DATA.exists():
        raise FileExistsError(DATA)
    code = sources()
    records, meta = assemble()
    decode(records, corpus.load()[0])
    if code!=sources():
        raise ValueError("Lesson source changed during preparation")
    with tempfile.TemporaryDirectory(dir=train.RUN) as tmp:
        folder = Path(tmp)/"prepared"
        folder.mkdir()
        (folder/"lessons.json").write_text(json.dumps(records)+"\n")
        meta.update(sources=code, file=digest(folder/"lessons.json"))
        (folder/"manifest.json").write_text(json.dumps(meta,sort_keys=True,indent=2)+"\n")
        folder.rename(DATA)
    print(meta["stages"])


if __name__=="__main__":
    main()
