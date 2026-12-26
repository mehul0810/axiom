"""Cache prompt-only features in shuffled, length-bucketed blocks on the CPU."""
import json
from pathlib import Path
import random
import tempfile

import numpy as np

from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest
from model.nano12 import spans
from . import digits,features,layout,prepare

BATCH = 128
BLOCK = BATCH*64
CACHE = prepare.RUN/"batches"


def size():
    return json.loads((prepare.HERE/"curriculum.json").read_text())["examples"]


def targets(values,ops):
    """Teacher labels for individual decimal cells, derived only from training rows."""
    cells = []
    def label(index,d,e,carry,op):
        if op=="+":
            c,r = divmod(d+e+carry,10)
        elif op=="-":
            borrow,r = divmod(d-e-carry,10)
            c = -borrow
        elif op=="*":
            c,r = divmod(d*e+carry,10)
        else:
            r,c = divmod(10*carry+d,e)
        cells.append((index,r,c))
        return r,c

    result = values[0]
    for op,y in zip(ops,values[1:],strict=True):
        result = digits.transition(label,result,y,op)
        if result is None:
            raise ValueError("Unsupported training cell")
    return str(result),cells


def sample(tok,row,encoding=None):
    _,mode,q,a,*extra = row
    data = features.encode(tok,q,encoding)
    words = data[0][0]
    # mode, span, operand positions 1..3, first op, second op or stop
    labels = [features.ACTIONS.index(mode),0,0,0,0,0,len(digits.OPERATIONS)]
    cells = tags = ()
    if mode=="span":
        i,j = spans.target(q,a,words)
        labels[1] = i*layout.WIDTH+j-i
    if mode=="typed":
        tags, = extra
    if mode=="number":
        positions,ops = extra
        labels[2:2+len(positions)] = positions
        labels[5:5+len(ops)] = [digits.OPERATIONS.index(op) for op in ops]
        result,cells = targets([int(words[i][0]) for i in positions],ops)
        if result!=a:
            raise ValueError("Cell targets disagree with final answer")
    return data,labels,tags,cells


def pack(rows):
    inputs = features.inputs([r[0] for r in rows])
    tags = np.zeros((*inputs[-1].shape,2),np.int32)
    cells = np.zeros((len(rows),6,4),np.int32)
    labels = np.asarray([r[1] for r in rows],np.int32)
    for j,(_,_,marked,steps) in enumerate(rows):
        if marked:
            tags[j,:len(marked)] = marked
        if steps:
            cells[j,:len(steps),:3] = steps
            cells[j,:len(steps),3] = 1
    return (*inputs,labels,tags,cells)


def pack_block(tok,lines,rng):
    examples = []
    for i in range(0,len(lines),512):
        rows = [json.loads(x) for x in lines[i:i+512]]
        encoded = tok.bpe.encode_batch([r[2] for r in rows],add_special_tokens=False)
        examples.extend(sample(tok,row,e) for row,e in zip(rows,encoded,strict=True))
    examples.sort(key=lambda r:((len(r[0][1])-1)//32,len(r[0][2])))
    order = list(range(0,len(examples),BATCH))
    rng.shuffle(order)
    for start in order:
        yield pack(examples[start:start+BATCH])


def signature():
    return {p.name:digest(p) for p in (Path(__file__),prepare.HERE/"curriculum.json",
            prepare.HERE/"features.py",prepare.HERE/"digits.py")}


def build():
    if CACHE.exists():
        raise FileExistsError(CACHE)
    spec = signature()
    # Verify every source before drawing from the dataset. Keep the raw lines
    # compact until their block is needed so memory scales with one block.
    next(prepare.load())
    lines = (prepare.DATA/"train.jsonl").read_bytes().splitlines()
    if len(lines)!=size():
        raise ValueError("Wrong row count")
    tok = Tokenizer()
    rng = random.Random(prepare.SEED)
    rng.shuffle(lines)
    stamps = []
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as tmp:
        folder = Path(tmp)
        for start in range(0,len(lines),BLOCK):
            path = folder/f"{start:07d}.npy"
            with path.open("xb") as f:
                for arrays in pack_block(tok,lines[start:start+BLOCK],rng):
                    for arr in arrays:
                        np.save(f,arr,allow_pickle=False)
            stamps.append([path.name,digest(path)])
            if start%(8*BLOCK)==0:
                print("Packed",min(start+BLOCK,len(lines)),flush=True)
        if signature()!=spec:
            raise ValueError("Encoding changed")
        (folder/"index.json").write_text(json.dumps(dict(spec=spec,files=stamps)))
        folder.rename(CACHE)
    print("Batch index",digest(CACHE/"index.json"))


def stream(start):
    index = json.loads((CACHE/"index.json").read_text())
    if index["spec"]!=signature():
        raise ValueError("Cache specification changed")
    for i,(name,sha) in enumerate(index["files"]):
        path = CACHE/f"{i*BLOCK:07d}.npy"
        if path.name!=name or digest(path)!=sha:
            raise ValueError("Invalid cached block")
        if (i+1)*BLOCK<=start*BATCH:
            continue
        with path.open("rb") as f:
            for j in range(i*BLOCK,min((i+1)*BLOCK,size()),BATCH):
                arrays = tuple(np.load(f,allow_pickle=False) for _ in range(8))
                if j>=start*BATCH:
                    yield arrays
            if f.read(1):
                raise ValueError("Trailing cache data")


if __name__=="__main__":
    build()
