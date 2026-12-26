"""Assemble checked span pairs, challenging non-copy tasks and verified rehearsal."""
from collections import Counter
import json
from pathlib import Path
import random
import sys
import tempfile

from model.nano.data import BASE,ROOT
from model.nano.tokenizer import ASSISTANT,EOS,USER,Tokenizer
from model.nano11 import prepare as previous,train as parent
from model.nano11.sources import digest,normal
from model.nano_lab.encoding import encode_pairs
from . import contrast,lessons,spans,varied

HERE = Path(__file__).parent
RUN = BASE/"experiment12"
DATA = RUN/"data"
SEED = 1201
COPY = ("field","prose","code")
REHEARSE = ("implementation","execution","math","logic","format","schema")
HARD = ("structured","quantity","trace","ordering")
QUOTAS = {**dict.fromkeys(COPY,10240), **dict.fromkeys(REHEARSE,3584), **dict.fromkeys(HARD,2304)}


def earlier_dev(tok,arrays):
    """Keep the parent's development prompts out of replay and measure false copies."""
    for kind in REHEARSE:
        for row in arrays["dev-"+kind]:
            for i,token in enumerate(row):
                if token==USER:
                    start = i+1
                elif token==ASSISTANT:
                    yield kind,tok.decode(row[start:i].tolist())


def negatives(manifest,tok):
    """Read complete, verified 1.1 source turns. Never replay education or evaluation data."""
    for group in ("programs","lessons"):
        if previous.load_pool(group)!=manifest["pools"][group]:
            raise ValueError("Rehearsal pool differs from the parent's pinned sources")
        for kind in previous.GROUPS[group]:
            if kind in REHEARSE:
                def rows(kind=kind,group=group):
                    for row in previous.read_rows(previous.RUN/group/kind):
                        ids = row.tolist()
                        cut = ids.index(ASSISTANT)
                        if ids[1]!=USER or ids[-1]!=EOS:
                            raise ValueError("Expected one rehearsal turn")
                        yield kind,tok.decode(ids[2:cut]),tok.decode(ids[cut+1:-1])
                yield kind,rows()


def collect(screen,heldout,pools):
    """Reject the entire pair on a collision. All source streams have work limits."""
    seen = set(heldout)
    counts,rejected = Counter(),Counter()
    rows = []

    def add(group):
        keys = {normal(q) for _,q,_ in group}
        if len(keys)!=len(group) or keys & seen:
            rejected["duplicate"]+=1
            return
        for kind,q,a in group:
            # This legacy logic template asks for direct lookup. Its label
            # would contradict the new instruction to copy a named field.
            if kind=="logic" and "chose the card marked" in q:
                rejected["direct_lookup"]+=1
                return
            if screen.matches(normal(q)) or screen.matches(normal(a)):
                rejected["overlap"]+=1
                return
            parts = spans.features(q)
            if parts is None:
                rejected["length"]+=1
                return
            if kind in COPY:
                spans.target(q,a,parts[0])
        seen.update(keys)
        rows.extend(group)
        counts.update(k for k,_,_ in group)

    for source,limit in [(lessons.records(SEED),6144),(varied.records(SEED),10240)]:
        for _ in range(30_000):
            a,b = next(source)
            if a[0]!=b[0] or a[0] not in COPY or a[2]==b[2]:
                raise ValueError("Expected matched pairs with changing answers")
            if counts[a[0]]<limit:
                add((a,b))
            if all(counts[k]==limit for k in COPY):
                break
        else:
            raise ValueError("Incomplete matched contrast set")
    for kind,pool in pools:
        for i,row in enumerate(pool):
            if i>=10_000 or counts[kind]==QUOTAS[kind]:
                break
            add([row])
    for i,row in enumerate(contrast.records(SEED)):
        if i>=20_000 or all(counts[k]==QUOTAS[k] for k in HARD):
            break
        if counts[row[0]]<QUOTAS[row[0]]:
            add([row])
    if counts!=QUOTAS:
        raise ValueError(f"Insufficient checked examples: {counts}")
    random.Random(SEED).shuffle(rows)
    return rows,dict(rejected)


def sources():
    files = [HERE/n for n in ("lessons.py","varied.py","contrast.py","spans.py","prepare.py","development.json")]
    files.extend([parent.HERE/"experiment.json",ROOT/"model/nano_lab/encoding.py",
                  ROOT/"model/nano/tokenizer.py",ROOT/"model/nano/vocab.json"])
    return {str(p.relative_to(ROOT)):digest(p) for p in files}


def build():
    if DATA.exists():
        raise FileExistsError(DATA)
    sys.path.insert(0,str(ROOT/"src"))
    from evals import blind12,grounding_cases,public
    from model.nano_lab.grounding import records
    from itertools import islice

    tok = Tokenizer()
    manifest = json.loads((parent.HERE/"experiment.json").read_text())
    arrays = parent.checked_data(manifest)
    dev = list(earlier_dev(tok,arrays))
    if len(dev)!=768:
        raise ValueError("Incomplete development split")
    prompts = previous.exclusions()
    prompts.extend(normal(c["prompt"]) for c in grounding_cases.cases()+blind12.cases())
    prompts.extend(normal(q) for _,q,_ in islice(records(1902),32768,32832))
    if len(prompts)!=950 or len(set(prompts))!=950:
        raise ValueError("Expected distinct frozen prompts")
    extra = json.loads((HERE/"development.json").read_text())
    if len(extra)!=64 or set(prompts).intersection(normal(c["prompt"]) for c in extra):
        raise ValueError("Overlapping development packet")
    screen = previous.Screen(prompts+[normal(c["prompt"]) for c in extra])
    rows,rejected = collect(screen,{normal(q) for _,q in dev},negatives(manifest,tok))
    tokens = 0
    for row in encode_pairs(tok,((q,a) for _,q,a in rows)):
        if len(row)>2049:
            raise ValueError("Overlong turn")
        tokens += len(row)-1
    RUN.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        folder = Path(tmp)
        path = folder/"train.jsonl"
        with path.open("w") as f:
            for row in rows:
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
        spec = dict(seed=SEED,sources=sources(),counts=QUOTAS,excluded_prompts=len(prompts),
                    screen=public.digest(prompts),rejected_groups=rejected,examples=len(rows),
                    turn_tokens=tokens,sha256=digest(path))
        (folder/"manifest.json").write_text(json.dumps(spec,indent=2,sort_keys=True)+"\n")
        folder.rename(DATA)
    print(json.dumps(spec,indent=2))


def load():
    spec = json.loads((HERE/"curriculum.json").read_text())
    if (spec!=json.loads((DATA/"manifest.json").read_text()) or spec["sources"]!=sources()
            or spec["counts"]!=QUOTAS or spec["sha256"]!=digest(DATA/"train.jsonl")):
        raise ValueError("Curriculum integrity check failed")
    with (DATA/"train.jsonl").open() as f:
        for line in f:
            yield json.loads(line)


if __name__=="__main__":
    build()
