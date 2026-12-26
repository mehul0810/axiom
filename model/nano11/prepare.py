"""Screen against frozen prompts, reserve development examples and pack intact turns."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile

import numpy as np

from model.nano.data import ROOT
from model.nano.tokenizer import BOS, EOS, USER, ASSISTANT, Tokenizer
from .collect import GROUPS, QUOTAS, RUN, SEED, source_hashes
from .sources import digest, normal

# Allocate millions of real prediction targets. Rehearse foundation skills in every stage.
STAGES = {
    256:  (15, 0, 0, 4, 3, 2, 1, 0),
    512:  (3, 14, 10, 7, 4, 4, 3, 0),
    1024: (1, 4, 3, 3, 2, 1, 2, 4),
    2048: (1, 2, 2, 1, 1, 1, 1, 1),
}
DATA = RUN/"packed"


def exclusions():
    sys.path.insert(0,str(ROOT/"src"))
    from evals import public, public_transfer, blind11
    cases = public.packet(public.CACHE,expanded=True)+public_transfer.cases()+blind11.cases()
    if len(cases)!=598:
        raise ValueError("Incomplete exclusions")
    return [normal(c["prompt"]) for c in cases]


class Screen:
    def __init__(self, prompts):
        self.exact = set(prompts)
        self.spans = set()
        self.prefixes = set()
        for prompt in prompts:
            words = prompt.split()
            for i in range(len(words)-11):
                self.spans.add(tuple(words[i:i+12]))
                self.prefixes.add(words[i])

    def matches(self, text):
        if text in self.exact:
            return True
        words = text.split()
        return any(w in self.prefixes and tuple(words[i:i+12]) in self.spans
                   for i,w in enumerate(words[:-11]))


def load_pool(group):
    folder = RUN/group
    spec = json.loads((folder/"manifest.json").read_text())
    if (spec["sources"]!=source_hashes(group) or
            any(digest(folder/k)!=spec["files"][k] for k in GROUPS[group])):
        raise ValueError(f"Wrong source or data for {group}")
    return spec


def read_rows(path):
    a = np.fromfile(path, dtype="<u2")
    i = 0
    while i<len(a):
        size = int(a[i])
        row = a[i+1:i+1+size]
        if size<3 or len(row)!=size or row[0]!=BOS or row[-1]!=EOS or row.max()>=16384:
            raise ValueError("Malformed record")
        yield row
        i += size+1


def packed(rows, width):
    # First fit among open bins by smallest remaining capacity that fits.
    import bisect
    bins = []
    free = []
    for row in rows:
        n = len(row)
        if n>width+1:
            raise ValueError("Refusing to truncate")
        pos = bisect.bisect_left(free,(n,))
        if pos==len(free):
            index = len(bins)
            bins.append(np.full(width+1,BOS,np.uint16))
            remain = width+1
        else:
            remain,index = free.pop(pos)
        off = width+1-remain
        bins[index][off:off+n] = row
        if remain-n>=4:
            bisect.insort(free,(remain-n,index))
    return np.stack(bins)


def assign(kind, source, screen, seen, rng):
    tok = Tokenizer()
    rows = []
    rejected = Counter()
    for row in read_rows(source):
        ids = row.tolist()
        if ids[1]==USER:
            split = ids.index(ASSISTANT)
            q = normal(tok.decode(ids[2:split]))
            a = normal(tok.decode(ids[split+1:-1]))
        else:
            q,a = normal(tok.decode(ids[1:-1])), ""
        key = hashlib.sha256(q.encode()).digest()
        if key in seen:
            rejected["duplicate"]+=1
            continue
        if kind=="education" and any(term in q for term in (
                "the following", "see also", "see list", "fishing road", "citation", "listed below",
                "in this article", "shown above", "shown below", "other websites", "in the table")):
            rejected["fragment"]+=1
            continue
        if screen.matches(q) or screen.matches(a):
            rejected["excluded"]+=1
            continue
        seen.add(key)
        rows.append(row)
    rng.shuffle(rows)
    # Development rows are excluded from every optimizer step.
    dev = rows[:128]
    rows = rows[128:]
    if kind=="education":
        rows.sort(key=lambda x:len(x)>257)
    if kind=="retrieval":
        rows.sort(key=lambda x:len(x)>1025)
    stages = {}
    start = 0
    for width, shares in STAGES.items():
        want = dict(zip(QUOTAS,shares))[kind]*1_000_000
        end = start
        tokens = 0
        while tokens<want:
            if end==len(rows) or len(rows[end])>width+1:
                raise ValueError(f"Insufficient {kind} for width {width}: {tokens}/{want}")
            tokens += len(rows[end])-1
            end += 1
        stages[width] = rows[start:end]
        start = end
    return stages,dev,dict(rejected)


def build():
    if DATA.exists():
        raise FileExistsError(DATA)
    prompts = exclusions()
    screen = Screen(prompts)
    seen = set()
    rng = random.Random(SEED)
    stages = {w:[] for w in STAGES}
    spec = dict(exclusion_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
                excluded_prompts=len(prompts), pools={}, categories={}, stages={}, files={},
                preparation=digest(Path(__file__)))
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        folder = Path(tmp)
        for group,kinds in GROUPS.items():
            spec["pools"][group] = load_pool(group)
            for k in kinds:
                assigned,dev,rejected = assign(k,RUN/group/k,screen,seen,rng)
                targets = 0
                count = 0
                for w,part in assigned.items():
                    stages[w].extend(part)
                    targets += sum(len(row)-1 for row in part)
                    count += len(part)
                spec["categories"][k] = dict(targets=targets,examples=count,rejected=rejected)
                print(k,spec["categories"][k],flush=True)
                width = max(256,2**(max(len(r) for r in dev)-2).bit_length())
                np.save(folder/f"dev-{k}",packed(dev,width))
        for w,rows in stages.items():
            rng.shuffle(rows)
            data = packed(rows,w)
            order = list(range(len(data)))
            rng.shuffle(order)
            data = data[order]
            targets = int(np.count_nonzero(data!=BOS))
            if targets!=sum(len(row)-1 for row in rows):
                raise ValueError("Packed target count differs")
            spec["stages"][str(w)] = dict(windows=len(data),targets=targets)
            np.save(folder/f"train-{w}",data)
            print(w,spec["stages"][str(w)],flush=True)
        spec["files"] = {p.name:digest(p) for p in folder.iterdir()}
        (folder/"manifest.json").write_text(json.dumps(spec,indent=2,sort_keys=True))
        folder.rename(DATA)


if __name__=="__main__":
    build()
