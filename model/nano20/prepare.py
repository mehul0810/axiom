"""Materialize a screened, reproducible mix with executable checks before admission."""
from collections import Counter
import json
from pathlib import Path
from random import Random
import re
import tempfile

from model.nano.tokenizer import ASSISTANT,Tokenizer
from model.nano11.sources import digest,normal
from model.nano12 import prepare as history
from model.nano16.train import fingerprint
from model.nano19 import prepare as previous,sequential_data as sequence
from model.nano_lab.encoding import encode_pairs
from . import code_data,corpus,grounding,pretrain,programs,verify_code

DATA = corpus.RUN/"lessons"
QUOTAS = dict(implementation=1024,execution=1024,math=1024,logic=1280,schema=1280,format=512)
FILES = ("train.json","dev.json","programs.json")


def sources():
    return {**pretrain.sources(),**{str(p.relative_to(corpus.HERE.parent)):digest(p) for p in
            (Path(__file__),Path(grounding.__file__),Path(programs.__file__),Path(code_data.__file__),
             Path(verify_code.__file__),Path(history.__file__),corpus.HERE.parent/"nano13"/"values.py")}}


def spans(rows,tok,held,count,dev):
    """A unique context on both sides identifies the answer in a real paragraph."""
    rng = Random(2051+int(dev))
    order = list(rows)
    rng.shuffle(order)
    result = []
    for row in order:
        text = tok.decode(row[1:-1].tolist())
        candidates = list(re.finditer(r"\b([A-Za-z]{2,} [A-Za-z]{2,}) ([A-Za-z]{3,}) ([A-Za-z]{2,} [A-Za-z]{2,})\b",text))
        rng.shuffle(candidates)
        for m in candidates:
            left,answer,right = m.groups()
            if text.count(left)!=1 or text.count(right)!=1 or answer.lower() in ("the","and","was","are","for"):
                continue
            prompt = (f'Which single word goes between "{left}" and "{right}" in the passage? Copy it exactly.'
                      if dev else rng.choice((
                          f'Copy the word between "{left}" and "{right}". Return only that word.',
                          f'What word comes immediately after "{left}" and before "{right}"? Answer with one word.',
                          f'Complete the quotation "{left} ___ {right}". Give only the missing word.')))
            question = text+"\n"+prompt
            if held.matches(question):
                continue
            if text.partition(left)[2].partition(right)[0].strip()!=answer:
                raise ValueError("Uncertain word span")
            result.append((question,answer))
            break
        if len(result)==count:
            return result
    raise ValueError("Not enough unambiguous contextual words")


def earlier(held,seen):
    # The pinned 1.2 pool contains only training turns in these six categories.
    quota = Counter()
    train,dev = [],[]
    for k,q,a in history.load():
        if k not in QUOTAS or quota[k]>=QUOTAS[k]+64 or held.matches(q) or normal(q) in seen:
            continue
        seen.add(normal(q))
        (dev if quota[k]<64 else train).append((k,q,a))
        quota[k]+=1
    if quota!={k:n+64 for k,n in QUOTAS.items()}:
        raise ValueError(f"Insufficient verified rehearsal {quota}")
    return train,dev


def assemble():
    train_text,dev_text,_ = corpus.load()
    tok = Tokenizer()
    held = corpus.screen()
    checks = []
    train_code,dev_code,weights,code = code_data.build(held,probe=lambda a,t:checks.append((a,t)))
    if [a for q,a in train_code+dev_code]!=[a for a,_ in checks] or len(checks)!=6400:
        raise ValueError("Incorrect code references")
    proof = verify_code.check(checks)
    print("Executable gate",proof,flush=True)
    train_language,dev_language,language = grounding.build(held)
    train,dev = [],[]
    for group,examples,validation in (
            ("program",train_code,dev_code),
            ("instruction",train_language,dev_language),
            ("passage",spans(train_text,tok,held,2048,False),spans(dev_text,tok,held,128,True))):
        train.extend((group,q,a) for q,a in examples)
        dev.extend((group,q,a) for q,a in validation)
    for factory in (sequence.links,sequence.arithmetic):
        train.extend(("reasoning",q,a) for q,a in sequence.pairs(factory,held,2063,512,False))
    train.extend(("call",q,a) for q,a in previous.calls(held,Random(2064),False,512))
    replay,check = earlier(held,{normal(q) for _,q,_ in dev+train})
    train.extend(replay)
    dev.extend(check)
    if len(train)!=24064 or len(dev)!=1024:
        raise ValueError("Incomplete training or development set")
    seen = set()
    for k,q,a in dev+train:
        if normal(q) in seen or held.matches(q) or not a.strip():
            raise ValueError(f"Duplicate, reserved or empty {k} example")
        seen.add(normal(q))
    Random(2044).shuffle(train)
    turns = list(encode_pairs(tok,((q,a) for _,q,a in train)))
    all_rows = turns+list(encode_pairs(tok,((q,a) for _,q,a in dev)))
    if max(map(len,all_rows))>384 or min(map(len,all_rows))<6:
        raise ValueError("Unexpected example length")
    info = dict(gate=proof,groups=dict(Counter(k for k,_,_ in train)),code=code,language=language,
                validation=dict(Counter(k for k,_,_ in dev)),dev=fingerprint(dev),train=fingerprint(train),
                tokens=sum(map(len,turns)),targets=sum(len(r)-r.tolist().index(ASSISTANT)-1 for r in turns))
    return train,dev,weights,info


def main():
    if DATA.exists():
        raise FileExistsError(DATA)
    code = sources()
    train,dev,weights,info = assemble()
    if sources()!=code:
        raise ValueError("Sources changed during preparation")
    with tempfile.TemporaryDirectory(dir=corpus.RUN) as tmp:
        folder = Path(tmp)/"data"
        folder.mkdir()
        for name,data in zip(FILES,(train,dev,weights),strict=True):
            (folder/name).write_text(json.dumps(data,sort_keys=True)+"\n")
        manifest = dict(sources=code,corpus=digest(corpus.DATA/"manifest.json"),data=info,
                        files={k:digest(folder/k) for k in FILES})
        (folder/"manifest.json").write_text(json.dumps(manifest,sort_keys=True,indent=2)+"\n")
        folder.rename(DATA)
    print(info,flush=True)


def load():
    spec = json.loads((DATA/"manifest.json").read_text())
    if (spec["sources"]!=sources() or digest(corpus.DATA/"manifest.json")!=spec["corpus"]
            or any(digest(DATA/k)!=spec["files"][k] for k in FILES)):
        raise ValueError("Changed lesson source, pool or reader")
    train,dev = (json.loads((DATA/k).read_text()) for k in FILES[:2])
    info = spec["data"]
    if (fingerprint(train)!=info["train"] or fingerprint(dev)!=info["dev"]
            or info["gate"]["checks"]!=64000):
        raise ValueError("Invalid training proof")
    turns = list(encode_pairs(Tokenizer(),((q,a) for _,q,a in train)))
    return turns,dev,spec


if __name__=="__main__":
    main()
