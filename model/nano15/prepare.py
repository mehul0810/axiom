"""Build, check and pin supervised decision labels from local verified sources."""
from collections import Counter
from itertools import chain, islice
import json
from pathlib import Path
from random import Random
import sys
import tempfile

from model.nano import audit
from model.nano.data import BASE,ROOT,compact
from model.nano.tokenizer import ASSISTANT,EOS,USER,Tokenizer
from model.nano11.prepare import Screen
from model.nano11.sources import digest,normal
from model.nano12 import spans
from model.nano13 import prepare as old
from model.nano14 import batches as decimal,development as prior
from model.nano_lab.encoding import encode_pairs
from . import development,features

HERE = Path(__file__).parent
RUN = BASE/"experiment15"
DATA = RUN/"data"
SEED = 1507
NUMERIC = ("stories","expressions","code")
RELATIONS = ("order","state","reading")
QUOTAS = {**dict.fromkeys(NUMERIC,48000),**dict.fromkeys(RELATIONS,24000),
          "original":12000,"prior":36000}


def sources():
    files = [HERE/f for f in ("prepare.py","problems.py","links.py","development.py","features.py",
                              "contexts.py","bridges.py")]
    files += [ROOT/p for p in ("model/nano/tokenizer.py","model/nano/vocab.json","model/nano/audit.py",
              "model/nano/corpus.json","model/nano11/prepare.py","model/nano11/sources.py",
              "model/nano12/spans.py","model/nano13/prepare.py","model/nano13/curriculum.json",
              "model/nano14/digits.py","model/nano14/batches.py","model/nano14/development.py",
              "model/nano_lab/encoding.py")]
    return {str(f.relative_to(ROOT)):digest(f) for f in files}


def reserved(tok):
    sys.path.insert(0,str(ROOT/"src"))
    from evals import blind14,blind15
    from evals.nano13_retention import turns
    held = old.reserve()
    held.extend(normal(q) for module in (prior,development) for _,q,_ in module.cases())
    held.extend(normal(c["prompt"]) for packet in (blind14,blind15) for c in packet.cases())
    familiar = [normal(q) for _,q,_ in turns(tok)]
    if len(held)!=2222 or len(set(held))!=len(held) or len(familiar)!=1792:
        raise ValueError("Missing or overlapping protected prompts")
    return Screen(held),set(familiar)


def replay(kind,tok):
    # Use only the original training split. Preserve earlier answer types,
    # including requests for equations that cannot use the numeric action.
    rng = Random(SEED)
    if kind=="original":
        rows = audit.arrays(BASE/"data")["mixed"]
        for idx in rng.sample(range(len(rows)),len(rows)):
            row = rows[idx].tolist()
            for i,t in enumerate(row):
                if t==USER:
                    start = i+1
                elif t==ASSISTANT:
                    prompt = tok.decode(row[start:i])
                    reply = i+1
                elif t==EOS:
                    yield [(prompt,tok.decode(row[reply:i]))]
    else:
        rows = [(q,a) for k,q,a,*_ in old.load() if k in old.DEFER or k in old.TYPED or k=="short"]
        rng.shuffle(rows)
        for row in rows:
            yield [row]


def groups(kind,tok,*,additional=False):
    from . import bridges,contexts,links,problems
    if additional:
        return {"stories":contexts,"reading":bridges}[kind].groups(SEED+100+list(QUOTAS).index(kind))
    if kind in NUMERIC+RELATIONS:
        module = problems if kind in NUMERIC else links
        return module.groups(kind,SEED+list(QUOTAS).index(kind))
    return replay(kind,tok)


def trace(words,positions,ops):
    indices = {i for i,w in enumerate(words) if w.isdecimal()}
    if (len(ops) not in (2,3) or len(positions)!=len(ops)+1 or
            len(indices)!=len(positions) or set(positions)!=indices or
            any(not words[i].isascii() or len(words[i])>3 for i in positions)):
        raise ValueError("Invalid operand positions")
    acc = int(words[positions[0]])
    cells = []
    for op,index in zip(ops,positions[1:],strict=True):
        if op not in features.OPS:
            raise ValueError("Unknown operation")
        other = int(words[index])
        operands = [other,acc] if op.startswith("r") else [acc,other]
        result,steps = decimal.targets(operands,[op.lstrip("r")])
        acc = int(result)
        cells.extend(steps)
    return str(acc),cells


def check(kind,q,a,*labels):
    words = spans.WORD.findall(q)
    if not 0<len(words)<=spans.LIMIT or not a.strip():
        raise ValueError("Invalid turn")
    if kind in NUMERIC:
        if trace(words,*labels)[0]!=a:
            raise ValueError("Incorrect numeric trace")
    elif kind in RELATIONS:
        if (not a.isalpha() or labels!=(words.index(a),) or
                any(w.isdecimal() for w in words)):
            raise ValueError("Invalid relation answer")
    elif kind not in QUOTAS or labels:
        raise ValueError("Unexpected rehearsal label")


def portions():
    for kind,n in QUOTAS.items():
        if kind in ("stories","reading"):
            yield kind,n//3,False
            yield kind,2*n//3,True
        else:
            yield kind,n,False


def collect(file,tok,screen,seen):
    stats = {}
    for kind,quota,additional in portions():
        counts = Counter()
        source = islice(groups(kind,tok,additional=additional),quota*4)
        while counts["examples"]<quota and (batch:=list(islice(source,128))):
            encoded = encode_pairs(tok,((r[0],r[1]) for r in chain.from_iterable(batch)))
            for group in batch:
                sizes = [len(next(encoded))-1 for _ in group]
                if max(sizes)>2047 or len(group)!=(2 if kind in NUMERIC+RELATIONS else 1):
                    raise ValueError("Incomplete or too long")
                keys = {normal(r[0]) for r in group}
                if len(keys)!=len(group) or keys & seen:
                    counts["duplicates"]+=1
                    continue
                if any(screen.matches(normal(v)) for r in group for v in r[:2]):
                    counts["overlap"]+=1
                    continue
                if len(group)==2 and group[0][1]==group[1][1]:
                    raise ValueError("Unchanged pair answer")
                for row in group:
                    check(kind,*row)
                    file.write(compact([kind,*row])+"\n")
                    if kind in NUMERIC:
                        counts[str(len(row[-1]))+"-step"]+=1
                seen.update(keys)
                counts["tokens"]+=sum(sizes)
                counts["examples"]+=len(group)
                if counts["examples"]>=quota:
                    break
        if counts["examples"]!=quota:
            raise ValueError(f"Insufficient {kind} data")
        if additional:
            counts["additional"] = quota
        stats[kind] = dict(counts+Counter(stats.get(kind,{})))
        print(kind,dict(counts),flush=True)
    return stats


def build():
    if DATA.exists():
        raise FileExistsError(DATA)
    RUN.mkdir(parents=True,exist_ok=True)
    inputs = sources()
    tok = Tokenizer()
    screen,seen = reserved(tok)
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        folder = Path(tmp)
        path = folder/"train.jsonl"
        with path.open("x") as f:
            stats = collect(f,tok,screen,seen)
        if inputs!=sources():
            raise ValueError("Generators changed")
        meta = dict(seed=SEED,sources=inputs,counts=stats,examples=sum(QUOTAS.values()),
                    tokens=sum(s["tokens"] for s in stats.values()),sha256=digest(path),
                    reserved=len(screen.exact))
        (folder/"manifest.json").write_text(json.dumps(meta,sort_keys=True,indent=2)+"\n")
        folder.rename(DATA)
        print(meta["sha256"],meta["examples"],meta["tokens"])


def load():
    meta = json.loads((HERE/"curriculum.json").read_text())
    if (meta!=json.loads((DATA/"manifest.json").read_text()) or meta["sources"]!=sources()
            or {k:s["examples"] for k,s in meta["counts"].items()}!=QUOTAS
            or meta["sha256"]!=digest(DATA/"train.jsonl")):
        raise ValueError("Curriculum mismatch")
    with (DATA/"train.jsonl").open() as f:
        for line in f:
            yield json.loads(line)


if __name__=="__main__":
    build()
