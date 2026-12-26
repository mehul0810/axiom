"""Admit intact paragraphs from previously unused articles of the pinned source."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile

import numpy as np

from model.nano.data import BASE
from model.nano.tokenizer import BOS,EOS,Tokenizer
from model.nano11 import prepare,sources
from model.nano11.sources import digest,normal
from model.nano17.prepare import Exclusions
from model.nano19 import prepare as prior

HERE = Path(__file__).parent
RUN = BASE/"experiment20"
DATA = RUN/"prose"
FILES = ("training.jsonl","development.jsonl")
NOISE = re.compile(r"\b(the following|other websites|this article|more information|shown|below|above|"
                   r"external links|related pages|see also|in this list|currently|as of|today|"
                   r"citation|listed|editors|disputed|born on|won the election|stub)\b|"
                   r"[=<>*#{}~\\]|\.{2,}|[!?]{2,}|[\x00-\x1f]",re.I)


def screen():
    from evals import unseen20
    held = prior.screen()
    extra = [normal(c["prompt"]) for c in unseen20.cases()]
    if len(set(extra))!=60 or held.exact.intersection(extra):
        raise ValueError("Overlapping transfer reserve")
    return Exclusions(held.exact | set(extra))


def partition(url):
    return int.from_bytes(sha256(url.encode()).digest()[:4],"big")%32==0


def eligible(text):
    return (160<=len(text)<=800 and not NOISE.search(text) and text.endswith(".")
            and re.search(r"[a-z)]\. [A-Z]",text) is not None
            and sum(c.isdigit() for c in text)<.035*len(text)
            and len(set(text.casefold().split()))>=20)


def select(records,excluded,tok,held):
    # A repeated run of twelve words may indicate a copied or templated
    # paragraph. Keep the first and never share it across article splits.
    seen = set()
    counts = Counter()
    for url,text in records:
        if not url or url in excluded or counts[url]>=4 or not eligible(text) or held.matches(text):
            continue
        words = re.sub(r"\d+","#",normal(text)).split()
        keys = {sha256(" ".join(words[i:i+12]).encode()).digest()[:16] for i in range(len(words)-11)}
        if keys & seen or len(keys)!=len(words)-11:
            continue
        ids = tok.encode(text)
        if len(ids)>224:
            continue
        if tok.decode(ids)!=text or any(BOS<=i<=BOS+3 for i in ids):
            raise ValueError("Invalid prose encoding")
        seen.update(keys)
        counts[url]+=1
        yield url,ids


def provenance(held):
    parent = json.loads((prepare.RUN/"education"/"manifest.json").read_text())
    if parent!=json.loads((HERE.parent/"nano11"/"experiment.json").read_text())["pools"]["education"]:
        raise ValueError("Unexpected 1.1 pool")
    urls = prepare.RUN/"education"/"articles.txt"
    if digest(urls)!=parent["files"][urls.name]:
        raise ValueError("Invalid article exclusions")
    return dict(wiki=sources.WIKI_SHA,excluded_articles=digest(urls),reserved=len(held.exact),
                screen=sha256(json.dumps(sorted(held.exact)).encode()).hexdigest(),
                code={p.name:digest(p) for p in (Path(__file__),Path(sources.__file__),
                                                HERE.parent/"nano"/"vocab.json")})


def build(path):
    if DATA.exists():
        raise FileExistsError(DATA)
    held = screen()
    spec = provenance(held)
    excluded = set((prepare.RUN/"education"/"articles.txt").read_text().splitlines())
    RUN.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RUN) as staging:
        folder = Path(staging)/"data"
        folder.mkdir()
        counts = Counter()
        articles = [set(),set()]
        with (folder/FILES[0]).open("w") as train,(folder/FILES[1]).open("w") as dev:
            for url,ids in select(sources.education(path),excluded,Tokenizer(),held):
                val = partition(url)
                articles[val].add(url)
                counts[FILES[val]]+=len(ids)+1
                (dev if val else train).write(json.dumps([url,ids],separators=(",",":"))+"\n")
        if (counts[FILES[0]]<850000 or counts[FILES[1]]<18000 or
                articles[0].intersection(articles[1])):
            raise ValueError(f"Incomplete or overlapping natural corpus {counts}")
        spec.update(targets=dict(counts),articles=list(map(len,articles)),
                    files={k:digest(folder/k) for k in FILES})
        (folder/"manifest.json").write_text(json.dumps(spec,indent=2,sort_keys=True)+"\n")
        folder.rename(DATA)
    print(json.dumps(spec,indent=2))


def load():
    spec = json.loads((DATA/"manifest.json").read_text())
    if any(spec[k]!=v for k,v in provenance(screen()).items()):
        raise ValueError("Changed prose provenance")
    groups = []
    for val,file in enumerate(FILES):
        if digest(DATA/file)!=spec["files"][file]:
            raise ValueError("Prose data changed")
        rows = []
        with (DATA/file).open() as f:
            for line in f:
                url,ids = json.loads(line)
                if partition(url)!=val or not 1<=len(ids)<=224:
                    raise ValueError("Unexpected document or length")
                rows.append(np.array([BOS,*ids,EOS],dtype=np.uint16))
        if sum(len(r)-1 for r in rows)!=spec["targets"][file]:
            raise ValueError("Incorrect target count")
        groups.append(rows)
    return groups[0],groups[1],spec


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wiki",type=Path)
    build(parser.parse_args().wiki)
