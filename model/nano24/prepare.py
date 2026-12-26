"""Verify complete reading contrasts and prior rehearsal before the GPU job."""
from collections import Counter
import json
from pathlib import Path
from random import Random
import tempfile

from evals import nano24_controls as controls
from evals.nano12_controls import save
from model.nano.data import BASE, ROOT
from model.nano.tokenizer import ASSISTANT, Tokenizer
from model.nano11.sources import digest, normal
from model.nano16.train import fingerprint
from model.nano21.prepare import Filter
from model.nano22 import balanced_data
from model.nano23 import prepare as previous, runtime
from model.nano_lab.encoding import encode_pairs
from . import stories, records

HERE = Path(__file__).parent
RUN = BASE/"experiment24"
DATA = RUN/"data"
SOURCES = dict(stories=stories,records=records)


def sources():
    paths = [Path(m.__file__) for m in (*SOURCES.values(),previous,controls,balanced_data)]
    paths.extend([Path(__file__),HERE/"PLAN.md",controls.PINS,runtime.PIN,balanced_data.DATA/"manifest.json"])
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def locate(tok,q,a):
    """Map an exact unique answer to inclusive BPE positions, including two role tokens."""
    if q.count(a)!=1 or not a.strip() or a!=a.strip():
        raise ValueError("Ambiguous reference span")
    encoding = tok.bpe.encode(q,add_special_tokens=False)
    start = q.index(a)
    indices = [i for i,(left,right) in enumerate(encoding.offsets)
               if left<start+len(a) and right>start]
    if not indices:
        return None
    lo,hi = indices[0],indices[-1]
    if tok.bpe.decode(encoding.ids[lo:hi+1]).strip()!=a:
        return None
    return lo+2,hi+2


def accept(unit,held,seen):
    keys = {normal(r[1]) for r in unit}
    if len(keys)!=len(unit) or len(unit)==2 and (unit[0][2]==unit[1][2] or unit[0][0]!=unit[1][0]):
        raise ValueError("Broken contrast")
    if keys&seen or any(held.matches(text) for _,q,a in unit for text in (q,a)):
        return False
    return True


def units(rows):
    return zip(rows[::2],rows[1::2],strict=True)


def build():
    tok = Tokenizer()
    held = controls.reserve()
    counts = Counter()
    seen = set()
    pool = dict(train=[],dev=[])
    for split in ("dev","train"):
        for source,author in SOURCES.items():
            incoming = author.development() if split=="dev" else author.training()
            for pair in units(incoming):
                for row in pair:
                    author.verify(*row)
                if not accept(pair,held,seen):
                    counts[source+"-overlap"] += 1
                    continue
                labels = [locate(tok,q,a) for _,q,a in pair]
                if None in labels:
                    counts[source+"-boundary"] += 1
                    continue
                for (family,q,a),span in zip(pair,labels,strict=True):
                    seen.add(normal(q))
                    pool[split].append((source,family,q,a,*span))
        if split=="dev":
            held = Filter(held.exact | seen)
    # Replay only verified, provenance-checked earlier records. Non-extractive
    # targets supervise the language model and teach the span head to abstain.
    prior,meta = previous.read()
    if runtime.verify()["data"]!=meta:
        raise ValueError("Changed rehearsal")
    rng = Random(2401)
    for kind in ("writing","transform","program"):
        pairs = list(units(prior["train"][kind]))
        rng.shuffle(pairs)
        added = 0
        for pair in pairs:
            if not accept(pair,held,seen) or any(a in q for _,q,a in pair):
                continue
            for family,q,a in pair:
                pool["train"].append(("replay",kind+"-"+family,q,a,-1,-1))
                seen.add(normal(q))
            added += 2
            if added==480:
                break
        if added<300:
            raise ValueError("Insufficient "+kind+" rehearsal")
    old = balanced_data.read()[0]["arms"]["balanced"]["earlier"]
    rng.shuffle(old)
    quota = Counter()
    for family,q,a in old:
        if not accept([(family,q,a)],held,seen):
            continue
        copy = a in q
        key = "earlier-copy" if copy else "earlier"
        if quota[key]>=1200:
            continue
        if copy and (len(a)<3 or q.count(a)!=1 or len(a.split())>4):
            continue
        span = locate(tok,q,a) if copy else (-1,-1)
        if not span:
            continue
        pool["train"].append(("replay",key,q,a,*span))
        seen.add(normal(q))
        quota[key]+=1
    if min(quota["earlier-copy"],quota["earlier"])<700:
        raise ValueError("Insufficient original rehearsal")
    return pool,dict(counts),len(held.exact)


def encode(rows):
    tok = Tokenizer()
    turns = encode_pairs(tok,((r[2],r[3]) for r in rows))
    for (_,_,q,a,start,end),ids in zip(rows,turns,strict=True):
        cut = ids.tolist().index(ASSISTANT)
        if len(ids)>384 or len(ids)-cut>384:
            raise ValueError("Oversize lesson")
        if (start,end)==(-1,-1):
            if a in q:
                raise ValueError("Conflicting abstention")
            start = end = cut
        elif not 2<=start<=end<cut or tok.decode(ids[start:end+1]).strip()!=a:
            raise ValueError("Span mismatch")
        yield ids,(cut,start,end)


def inspect(pool):
    inventory = {}
    for split,rows in pool.items():
        counts = Counter(r[0] for r in rows)
        if any(counts[k]<(150 if split=="dev" else 3000) for k in SOURCES):
            raise ValueError("Insufficient clean "+split+" examples")
        tokens = targets = 0
        for ids,(cut,_,_) in encode(rows):
            tokens += len(ids)
            targets += len(ids)-cut-1
        inventory[split] = dict(counts=dict(counts),rows=len(rows),tokens=tokens,targets=targets,
                                abstentions=sum(r[-1]==-1 for r in rows))
    return inventory


def read():
    manifest = json.loads((DATA/"manifest.json").read_text())
    pool = json.loads((DATA/"records.json").read_text())
    if (manifest["sources"]!=sources() or manifest["sha256"]!=fingerprint(pool)
            or manifest["inventory"]!=inspect(pool)):
        raise ValueError("Changed data or quality gates")
    return pool,manifest


def main():
    controls.controls()
    RUN.mkdir(exist_ok=True)
    if DATA.exists():
        raise FileExistsError(DATA)
    original = sources()
    pool,rejected,reserved = build()
    inventory = inspect(pool)
    if original!=sources():
        raise ValueError("Changed preparation inputs")
    manifest = dict(sources=original,sha256=fingerprint(pool),inventory=inventory,
                    rejected_pairs=rejected,reserved=reserved)
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        folder = Path(tmp)/"data"
        folder.mkdir()
        save(folder/"records.json",pool)
        save(folder/"manifest.json",manifest)
        folder.rename(DATA)
    print(read()[1]["inventory"],rejected)


if __name__=="__main__":
    main()
