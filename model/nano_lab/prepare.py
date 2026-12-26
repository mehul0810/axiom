"""Build a bounded, replayable supervised study without touching historical data."""
from collections import Counter
import json
from pathlib import Path
import random
import tempfile

import numpy as np

from model.nano.data import BASE, ROOT
from model.nano.tokenizer import BOS, Tokenizer
from model.nano11.prepare import Screen, exclusions, packed
from model.nano11.sources import digest, normal
from .encoding import encode_pairs
from .engine import labels
from .grounding import records

LAB = BASE/"grounding"
DATA = LAB/"data"
HERE = Path(__file__).parent
WIDTH = 256
PAIRS = 16_384
SEED = 1902
CATEGORIES = ("copy", "retrieval", "json", "tool")


def samples(screen, pairs=PAIRS):
    """Drop the whole pair if either prompt overlaps. Keep equal quotas."""
    counts = Counter()
    source = records(SEED)
    selected = []
    rejected = 0
    for _ in range(pairs*3):
        a,b = next(source),next(source)
        if a[0]!=b[0] or a[0] not in CATEGORIES or a[2]==b[2]:
            raise ValueError("Malformed contrast pair")
        if counts[a[0]]>=pairs//len(CATEGORIES):
            continue
        if any(screen.matches(normal(text)) for _,q,y in (a,b) for text in (q,y)):
            rejected += 1
            continue
        counts[a[0]] += 1
        selected.extend((a,b))
        if len(selected)==pairs*2:
            break
    if len(selected)!=pairs*2 or len({normal(q) for _,q,_ in selected})!=len(selected):
        raise ValueError("Insufficient distinct lessons")
    return selected,rejected


def build():
    import sys
    sys.path.insert(0,str(ROOT/"src"))
    from evals import grounding_cases, public
    if DATA.exists():
        raise FileExistsError(DATA)
    previous = exclusions()
    fresh = [normal(c["prompt"]) for c in grounding_cases.cases()]
    if len(set(fresh))!=160 or set(fresh).intersection(previous):
        raise ValueError("Expected 160 new cases")
    rows,rejected = samples(Screen(previous+fresh))
    tok = Tokenizer()
    encoded = list(encode_pairs(tok, ((q,a) for _,q,a in rows)))
    if len(encoded)!=len(rows):
        raise ValueError("Lost a training record")
    # Shuffle counterfactuals apart before packing so answers cannot rely on adjacency.
    rng = random.Random(SEED)
    rng.shuffle(encoded)
    array = packed(encoded, WIDTH)
    order = list(range(len(array)))
    rng.shuffle(order)
    array = array[order]
    targets = int(np.count_nonzero(array!=BOS))
    if targets!=sum(len(r)-1 for r in encoded):
        raise ValueError("Changed target count")
    LAB.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LAB) as tmp:
        folder = Path(tmp)
        np.save(folder/"train",array)
        spec = dict(seed=SEED,examples=len(rows),categories=dict(Counter(k for k,_,_ in rows)),
                    excluded_prompts=len(previous+fresh),rejected_pairs=rejected,
                    screening=public.digest(previous+fresh),tokens=targets,
                    answers=int(labels(array).sum()),width=WIDTH,windows=len(array),
                    sources={str(p.relative_to(ROOT)):digest(p) for p in (
                        HERE/"grounding.py", HERE/"encoding.py", HERE/"prepare.py",
                        ROOT/"model/nano11/prepare.py", ROOT/"model/nano/tokenizer.py",
                        ROOT/"model/nano/vocab.json")},
                    sha256=digest(folder/"train.npy"))
        (folder/"manifest.json").write_text(json.dumps(spec,sort_keys=True,indent=2)+"\n")
        folder.rename(DATA)
        print(json.dumps(spec))


def load():
    spec = json.loads((HERE/"study.json").read_text())
    if json.loads((DATA/"manifest.json").read_text())!=spec or digest(DATA/"train.npy")!=spec["sha256"]:
        raise ValueError("Unverified study data")
    data = np.load(DATA/"train.npy",mmap_mode="r",allow_pickle=False)
    if data.dtype!=np.uint16 or data.shape!=(spec["windows"],WIDTH+1):
        raise ValueError("Wrong study array")
    return data


if __name__=="__main__":
    build()
