"""One shuffled pass of immutable, length-bucketed prompt and target arrays."""
import json
from pathlib import Path
from random import Random
import tempfile
import numpy as np

from model.nano11.sources import digest
from . import features as ft,prepare,protection

CACHE = prepare.RUN/"batches"
BATCH = 128
BLOCK = 64*BATCH
SIZE = sum(prepare.QUOTAS.values())
STEPS = (SIZE+BATCH-1)//BATCH


def signature():
    return {p.name:digest(p) for p in (Path(__file__),prepare.HERE/"curriculum.json",
                    prepare.HERE/"protection.py",prepare.HERE/"protection.sha256")}


def sample(row,matched):
    kind,q,a,*labels = row
    data = ft.encode(q)
    # action, word, operand pointers, step operations, 3-step flag, route weight
    y = [ft.KEEP,0,0,0,0,0,0,0,0,0,6 if matched else 2]
    cells = []
    if kind in prepare.NUMERIC:
        pos,ops = labels
        value,cells = prepare.trace([p[0] for p in data[0]],pos,ops)
        if value!=a:
            raise ValueError("Invalid numeric targets")
        y[0] = ft.NUMBER
        y[2:2+len(pos)] = pos
        y[6:6+len(ops)] = [ft.OPS.index(op) for op in ops]
        y[9] = int(len(ops)==3)
        y[10] = 1
    elif kind in prepare.RELATIONS:
        y[0],y[1],y[10] = ft.WORD,labels[0],1
    # Supervise deference whenever the frozen language path already agrees.
    # Still supervise the underlying plan so the reader learns the task.
    y.append(ft.KEEP if matched else y[0])
    return data,y,cells


def pack(rows):
    inputs = ft.inputs([r[0] for r in rows])
    labels = np.asarray([r[1] for r in rows],np.int32)
    targets = np.zeros((len(rows),9,4),np.int32)
    for j,(_,_,steps) in enumerate(rows):
        if steps:
            targets[j,:len(steps),:3] = steps
            targets[j,:len(steps),3] = 1
    return *inputs,labels,targets


def build():
    if CACHE.exists():
        raise FileExistsError(CACHE)
    spec = signature()
    correct = protection.load()
    next(prepare.load())
    lines = (prepare.DATA/"train.jsonl").read_bytes().splitlines()
    if len(lines)!=SIZE:
        raise ValueError("Incomplete training rows")
    rng = Random(prepare.SEED)
    indices = list(range(SIZE))
    rng.shuffle(indices)
    stamps = []
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as tmp:
        folder = Path(tmp)
        for start in range(0,SIZE,BLOCK):
            rows = [sample(json.loads(lines[i]),i in correct) for i in indices[start:start+BLOCK]]
            rows.sort(key=lambda r:len(r[0][0]))
            offsets = list(range(0,len(rows),BATCH))
            rng.shuffle(offsets)
            path = folder/f"{start:07d}.npy"
            with path.open("xb") as f:
                for j in offsets:
                    for arr in pack(rows[j:j+BATCH]):
                        np.save(f,arr,allow_pickle=False)
            stamps.append([path.name,digest(path)])
            if start%(8*BLOCK)==0:
                print("Packed",min(start+BLOCK,SIZE),flush=True)
        if signature()!=spec:
            raise ValueError("Cache sources changed")
        (folder/"index.json").write_text(json.dumps(dict(spec=spec,files=stamps)))
        folder.rename(CACHE)
    print(digest(CACHE/"index.json"))


def stream(epoch,start=0):
    index = json.loads((CACHE/"index.json").read_text())
    if index["spec"]!=signature() or len(index["files"])!=(SIZE+BLOCK-1)//BLOCK:
        raise ValueError("Wrong cache")
    order = list(range(len(index["files"])))
    Random(prepare.SEED+epoch).shuffle(order)
    step = 0
    for i in order:
        name,sha = index["files"][i]
        path = CACHE/f"{i*BLOCK:07d}.npy"
        if path.name!=name or digest(path)!=sha:
            raise ValueError("Invalid cached block")
        with path.open("rb") as f:
            for j in range(i*BLOCK,min((i+1)*BLOCK,SIZE),BATCH):
                arrays = tuple(np.load(f,allow_pickle=False) for _ in range(6))
                if step>=start:
                    yield arrays
                step+=1
            if f.read(1):
                raise ValueError("Trailing cache data")
    if step!=STEPS:
        raise ValueError("Unexpected update count")


if __name__=="__main__":
    build()
