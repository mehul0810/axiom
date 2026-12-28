"""Screen intact training rows. Evaluation prompts may only veto rows."""
from collections import Counter
import ast
import json
from pathlib import Path
import random
import re
import numpy as np
from model.nano11 import prepare as wiki
from model.nano20.corpus import eligible
from model.nano21 import prepare as lessons
from model.nano35 import corpus
from model.nano38 import prepare as p

ROOT = p.BASE/"experiment41"
HERE = Path(__file__).parent
DATA = ROOT/"train.npz"
PIN = HERE/"data.json"


def generated(rng,n):
    """Paired requests for a call or result. Validate argument identity and computation."""
    units = "books tickets boxes lamps cables shirts chairs bags cups cards pencils folders".split()
    for i in range(n):
        item = rng.choice(units)
        groups,each,removed = rng.randint(2,60),rng.randint(2,36),rng.randint(1,18)
        if removed>=each*groups:
            continue
        verb = rng.choice(("count","remaining","available","inventory","leftover","total"))
        name = verb+"_"+item
        names = rng.choice([("packs","size","sold"),("boxes","quantity","used"),
                            ("groups","each","missing"),("bundles","amount","removed")])
        a,b,c = names
        values = dict(zip(names,(groups,each,removed)))
        text = rng.choice((
            f"A shop had {groups} packs of {each} {item} each. It sold {removed} {item}.",
            f"There were {each} {item} per pack. Of the {groups} packs in stock, {removed} individual {item} were removed in total.",
            f"We unpacked {groups} sets, each containing {each} {item}. We gave away {removed} individual {item}."
        ))
        sig = f"{name}({a}, {b}, {c})"
        request = rng.choice(("Write a Python call with named arguments for",
                              "Give only the keyword-argument invocation of",
                              "Use keyword arguments to call"))
        call = f"{name}({a}={groups}, {b}={each}, {c}={removed})"
        tree = ast.parse(call,mode="eval").body
        if (tree.func.id!=name or tree.args or
                {k.arg:ast.literal_eval(k.value) for k in tree.keywords}!=values):
            raise ValueError("Incorrect call")
        result = groups*each-removed
        if sum([each]*groups)!=result+removed:
            raise ValueError("Invalid arithmetic")
        yield text+"\n"+request+" "+sig+".", " "+call
        yield text+"\nHow many "+item+" remain? Give just the number.", " "+str(result)


def articles():
    admitted = set(p.natural.load()["paragraphs"])
    for split,_,passage,items in corpus.articles():
        if split!="train" or passage not in admitted:
            continue
        for qa in items:
            if qa["is_impossible"] or len(qa["answers"])!=1:
                continue
            entry = qa["answers"][0]
            q = qa["question"].strip()
            a,i = entry["text"],entry["answer_start"]
            if (not re.fullmatch(r"[A-Z][^?]{18,140}\?",q) or corpus.BAD.search(q)
                    or not re.fullmatch(r"[A-Za-z0-9]+(?: [A-Za-z0-9]+){1,5}",a)
                    or a.lower() in q.lower() or passage.lower().count(a.lower())!=1
                    or passage[i:i+len(a)]!=a or not re.search(r"\b"+a+r"\b",passage)
                    or not {s for s in q.lower().split() if len(s)>4}&set(passage.lower().split())):
                continue
            yield passage+"\n"+q+"\nCopy the exact phrase.", " "+a


def paragraphs(tok):
    pool = wiki.load_pool("education")
    if pool!=json.loads((p.ROOT/"model/nano11/experiment.json").read_text())["pools"]["education"]:
        raise ValueError("Unmatched Wikimedia source")
    groups,_,_ = wiki.assign("education",wiki.RUN/"education/education",
                             wiki.Screen(wiki.exclusions()),set(),random.Random(wiki.SEED))
    for batch in groups.values():
        for row in batch:
            if len(row)<=385:
                text = tok.decode(row[1:-1].tolist())
                if eligible(text) and corpus.quality(text):
                    yield text,None


def build():
    if DATA.exists() or PIN.exists():
        raise FileExistsError(DATA)
    tok,rng = p.Tokenizer(),random.Random(4101)
    held = p.reserved(p.material.read(),p.natural.load()["articles"])
    screen = p.Filter(held)
    seen = set()
    pools = {}
    existing = p.load()["train"]
    for row in existing:
        split = np.flatnonzero(row==p.ASSISTANT)
        q = row[2:split[0]] if len(split) else row[1:-1]
        seen.add(p.normal(tok.decode(q.tolist())))
    pools["rehearsal"] = list({r.tobytes():r for r in existing}.values())
    records,_ = lessons.read()
    sources = dict(phrases=articles(),instructions=((q,a) for _,turns in records["stages"]
                   for k,q,a in turns if k in ("instruction","reasoning","program")),
                   calls_and_math=generated(rng,32000),education=paragraphs(tok))
    for name,source in sources.items():
        def clean():
            for q,a in source:
                key = p.normal(q)
                if key in seen or screen.matches(q) or (a and screen.matches(a)):
                    continue
                seen.add(key)
                yield q,a
        encode = p.documents if name=="education" else p.encoding.encode_pairs
        pools[name] = [r for r in encode(tok,clean()) if len(r)<=385]
        print(name,len(pools[name]),flush=True)
    rows = []
    for name,group in pools.items():
        if not group:
            raise ValueError(name)
        rows.extend((name,r) for r in group)
    rng.shuffle(rows)
    batch = []
    counts = Counter()
    total = 0
    for _ in range(3):
        for name,row in rows:
            batch.append(row)
            n,_ = p.targets(row)
            total += n
            counts[name] += n
            if total>=25_000_000:
                break
        if total>=25_000_000:
            break
    print(total,counts,flush=True)
    if total<25_000_000:
        raise ValueError("Insufficient diversity")
    with DATA.open("xb") as f:
        np.savez(f,**p.pack(dict(train=batch)))
    p.save(PIN,dict(sha=digest(DATA),files=p.files([Path(__file__),p.PIN,p.natural.PIN,
                 p.ROOT/"model/nano11/experiment.json",Path(lessons.__file__),Path(corpus.__file__)]),
                 unique=len({r.tobytes() for r in batch}),records=len(batch),
                 targets=total,groups=dict(counts)))


digest = p.digest
if __name__=="__main__":
    build()
