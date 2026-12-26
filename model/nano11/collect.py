"""Build independent, immutable token pools. Quotas count non-padding targets."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from model.nano.data import BASE
from model.nano.tokenizer import ASSISTANT, BOS, EOS, USER, Tokenizer
from . import lessons, sources

RUN = BASE / "experiment11"
QUOTAS = dict(education=20, implementation=20, execution=15, math=15,
              logic=10, format=8, schema=7, retrieval=5)
GROUPS = {"education": ["education"], "lessons": ["math","logic","format","schema"],
          "programs": ["implementation","execution","retrieval"]}
SEED = 1101


def source_hashes(group):
    files = ["collect.py","sources.py"]
    if group != "education":
        files.append(group+".py")
    return {name:sources.digest(Path(__file__).with_name(name)) for name in files}


def stream(group, wiki, active):
    if group == "education":
        for url, passage in sources.education(wiki):
            yield group, url, passage
    elif group == "programs":
        from .programs import records
        yield from records(SEED)
    else:
        iterators = {k:lessons.records(k, SEED+i) for i,k in enumerate(GROUPS[group])}
        while active:
            for k in sorted(active):
                yield k, *next(iterators[k])


def build(group, wiki):
    RUN.mkdir(parents=True,exist_ok=True)
    target = RUN/group
    if target.exists():
        raise FileExistsError(target)
    tok = Tokenizer()
    names = GROUPS[group]
    hashes = source_hashes(group)
    with tempfile.TemporaryDirectory(dir=RUN) as staging:
        temp = Path(staging)
        stats = {k:dict(rows=0, targets=0, duplicates=0, oversized=0, max_size=0) for k in names}
        active = set(names)
        seen = set()
        with ExitStack() as stack:
            files = {k:stack.enter_context((temp/k).open('wb')) for k in names}
            if group=="education":
                urls = stack.enter_context((temp/"articles.txt").open("w"))
            for k,prompt,answer in stream(group,wiki,active):
                if k not in active:
                    continue
                st = stats[k]
                if not prompt.strip() or not answer.strip():
                    raise ValueError("Empty record")
                content = answer if k=="education" else prompt
                key = hashlib.sha256(sources.normal(content).encode()).digest()
                if key in seen:
                    st["duplicates"] += 1
                    if st["duplicates"]>3_000_000:
                        raise ValueError(f"Exhausted unique records in {k}")
                    continue
                a = tok.encode(answer)
                if tok.decode(a)!=answer:
                    raise ValueError("Answer round trip")
                if k=="education":
                    row = [BOS,*a,EOS]
                else:
                    q = tok.encode(prompt)
                    if tok.decode(q)!=prompt:
                        raise ValueError("Prompt round trip")
                    row = [BOS,USER,*q,ASSISTANT,*a,EOS]
                limit = 2049 if k=="retrieval" else 513 if k in ("implementation","execution","education") else 257
                if len(row)>limit:
                    st["oversized"] += 1
                    continue
                if k=="education":
                    urls.write(prompt+"\n")
                seen.add(key)
                files[k].write(np.asarray([len(row), *row],dtype="<u2").tobytes())
                st["rows"]+=1
                st["targets"]+=len(row)-1
                st["max_size"]=max(st["max_size"],len(row))
                if st["rows"]%50000==0:
                    print(k, st, flush=True)
                # Leave room for validation, filtering and whole-turn quota rounding.
                if st["targets"]>=QUOTAS[k]*1_040_000:
                    active.remove(k)
                    if not active:
                        break
        if active or source_hashes(group)!=hashes:
            raise ValueError(f"Source incomplete or changed {active}")
        manifest = dict(stats=stats, sources=hashes, files={p.name:sources.digest(p) for p in temp.iterdir()})
        (temp/"manifest.json").write_text(json.dumps(manifest,indent=2))
        print(manifest,flush=True)
        temp.rename(target)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=GROUPS)
    parser.add_argument("--wiki",type=Path)
    opts = parser.parse_args()
    if opts.group=="education" and not opts.wiki:
        parser.error("Provide --wiki PATH")
    build(opts.group, opts.wiki)
