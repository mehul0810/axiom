"""Build the 25M-token Nano 1.4 experiment from checked, complete instructions."""
from collections import Counter
from itertools import chain, islice
import json
import operator
from pathlib import Path
import random
import sys
import tempfile

from model.nano.data import BASE,ROOT
from model.nano.tokenizer import Tokenizer
from model.nano11.prepare import Screen
from model.nano11.sources import digest,normal
from model.nano12 import spans
from model.nano13 import prepare as earlier
from model.nano13.values import compact,WIDTH
from model.nano_lab.encoding import encode_pairs
from . import development,layout,quantities,relations,structured

HERE = Path(__file__).parent
RUN = BASE/"experiment14"
DATA = RUN/"data"
SEED = 1401
BUDGET = dict(math=5_000_000,logic=5_000_000,output=3_750_000,
              structured=3_750_000,reading=2_500_000,rehearsal=5_000_000)
OPS = {"+":operator.add,"-":operator.sub,"*":operator.mul,"//":operator.floordiv,"%":operator.mod}


def sources():
    files = [HERE/f for f in ("development.py","relations.py","quantities.py","layout.py",
                              "structured.py","prepare.py")]
    files += [earlier.HERE/"structured.py",earlier.HERE/"values.py",
              earlier.HERE/"curriculum.json",earlier.HERE/"prepare.py",ROOT/"model/nano/tokenizer.py",
              ROOT/"model/nano/vocab.json",ROOT/"model/nano_lab/encoding.py",ROOT/"model/nano12/spans.py"]
    return {str(f.relative_to(ROOT)):digest(f) for f in files}


def exclusions():
    sys.path.insert(0,str(ROOT/"src"))
    from evals import blind14
    from evals.nano13_retention import turns
    reserved = earlier.reserve()
    reserved.extend(normal(q) for _,q,_ in development.cases())
    reserved.extend(normal(c["prompt"]) for c in blind14.cases())
    if len(reserved)!=1782 or len(set(reserved))!=1782:
        raise ValueError("Missing or overlapping development or evaluation prompts")
    old_dev = [normal(q) for _,q,_ in turns(Tokenizer())]
    if len(old_dev)!=1792:
        raise ValueError("Incomplete earlier development split")
    return Screen(reserved),set(old_dev)


def check(row):
    mode,q,a,*extra = row
    words = list(spans.WORD.finditer(q))
    if not 1<=len(words)<=spans.LIMIT or not a.strip():
        raise ValueError("Unsupported example")
    if mode=="span":
        i,j = spans.target(q,a,words)
        if j-i>=WIDTH:
            raise ValueError("Span too long")
    elif mode=="number":
        positions,ops = extra
        if (len(ops) not in (1,2) or len(positions)!=len(ops)+1
                or len(set(positions))!=len(positions)
                or any(not 0<=i<len(words) or not words[i][0].isascii() or
                       not words[i][0].isdigit() or len(words[i][0])>3 for i in positions)):
            raise ValueError("Invalid numeric supervision")
        result,*rest = [int(words[i][0]) for i in positions]
        for op,n in zip(ops,rest,strict=True):
            result = OPS[op](result,n)
            if not 0<=result<=999:
                raise ValueError("Bad numeric intermediate")
        if str(result)!=a:
            raise ValueError("Wrong numeric label")
    elif mode=="typed":
        if len(extra)!=1 or layout.decode(q,words,extra[0])!=a:
            raise ValueError("Invalid source roles")
    elif mode!="defer":
        raise ValueError("Unknown action")


def rehearsal():
    """Sample complete prior groups. Do not defer a new arithmetic or ordering action."""
    groups = []
    rows = iter(earlier.load())
    for first in rows:
        k = first[0]
        if k in earlier.DEFER:
            # Never teach the old fallback for supported number, order or
            # schema tasks, even if the phrasing differs from a new pair.
            if k in ("format","implementation") or (k=="execution" and not first[2].isdecimal()):
                groups.append([("defer",*first[1:])])
        else:
            other = next(rows)
            if k!=other[0]:
                raise ValueError("Split rehearsal group")
            mode = "span" if k in earlier.COPY else "typed"
            groups.append([(mode,*row[1:]) for row in (first,other)])
    random.Random(SEED).shuffle(groups)
    yield from groups


def stream(kind):
    if kind=="rehearsal":
        yield from rehearsal()
        return
    if kind in ("math","output"):
        source,mode = quantities.records(SEED,kind),"number"
    elif kind=="structured":
        source,mode = structured.records(SEED),"typed"
    else:
        source,mode = relations.records(SEED,kind),"span"
    for pair in islice(source,250_000):
        yield [(mode,*row) for row in pair]


def groups(kind,tok):
    source = stream(kind)
    while batch := list(islice(source,128)):
        encoded = encode_pairs(tok,((r[1],r[2]) for r in chain.from_iterable(batch)))
        for group in batch:
            sizes = [len(next(encoded))-1 for row in group]
            if max(sizes)>2048:
                raise ValueError("Turn over context")
            yield group,sum(sizes)


def collect(path,screen,seen):
    tok = Tokenizer()
    stats = {}
    with path.open("x") as file:
        for kind,budget in BUDGET.items():
            counts = Counter()
            for group,size in groups(kind,tok):
                keys = {normal(r[1]) for r in group}
                if len(keys)!=len(group) or keys & seen:
                    counts["duplicates"]+=1
                    continue
                if any(screen.matches(normal(v)) for r in group for v in r[1:3]):
                    counts["overlap"]+=1
                    continue
                if len(group)==2 and group[0][2]==group[1][2]:
                    raise ValueError("Unchanged answer")
                for row in group:
                    check(row)
                    file.write(compact([kind,*row])+"\n")
                    counts["examples"]+=1
                    counts[row[0]]+=1
                seen.update(keys)
                counts["tokens"]+=size
                if counts["tokens"]>=budget:
                    break
            if counts["tokens"]<budget:
                raise ValueError(f"Insufficient checked {kind} data: {counts}")
            stats[kind] = dict(counts)
            print(kind,stats[kind],flush=True)
    return stats


def build():
    if DATA.exists():
        raise FileExistsError(DATA)
    RUN.mkdir(parents=True,exist_ok=True)
    inputs = sources()
    screen,dev = exclusions()
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        folder = Path(tmp)
        path = folder/"train.jsonl"
        stats = collect(path,screen,dev)
        if inputs!=sources():
            raise ValueError("Generators changed during preparation")
        meta = dict(sources=inputs,counts=stats,seed=SEED,sha256=digest(path),
                    examples=sum(c["examples"] for c in stats.values()),
                    tokens=sum(c["tokens"] for c in stats.values()),reserved=len(screen.exact))
        (folder/"manifest.json").write_text(json.dumps(meta,sort_keys=True,indent=2)+"\n")
        folder.rename(DATA)
        print(meta["sha256"],meta["examples"],meta["tokens"])


def load():
    meta = json.loads((HERE/"curriculum.json").read_text())
    if (meta!=json.loads((DATA/"manifest.json").read_text()) or meta["sources"]!=sources()
            or any(meta["counts"][k]["tokens"]<v for k,v in BUDGET.items())
            or meta["sha256"]!=digest(DATA/"train.jsonl")):
        raise ValueError("Training data mismatch")
    with (DATA/"train.jsonl").open() as f:
        for line in f:
            yield json.loads(line)


if __name__=="__main__":
    build()
