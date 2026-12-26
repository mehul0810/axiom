"""Measure the frozen language path on a training-only sample for loss weighting."""
from collections import Counter
import json
from pathlib import Path
import numpy as np

from axiom_resources import Planner,model_session
from model.nano.tokenizer import ASSISTANT,BOS,EOS,USER,Tokenizer
from model.nano11.sources import digest
from model.nano14.runtime import PARENT,parent
from . import prepare

PATH = prepare.RUN/"protection.json"
SAMPLE = {k:4096 if k in ("original","prior") else 768 for k in prepare.QUOTAS}


def sample():
    counts = Counter()
    tok = Tokenizer()
    records = []
    for i,(k,q,a,*_) in enumerate(prepare.load()):
        if counts[k]>=SAMPLE[k]:
            continue
        # Compare the verified token sequence, including the stop. Teacher
        # forcing gives a cheap full-sequence agreement proxy, never labels.
        prefix = [BOS,USER,*tok.encode(q),ASSISTANT]
        answer = [*tok.encode(a),EOS]
        records.append((i,k,len(prefix),prefix+answer))
        counts[k]+=1
        if counts==SAMPLE:
            break
    if counts!=SAMPLE:
        raise ValueError("Incomplete protection sample")
    return sorted(records,key=lambda r:len(r[-1]))


def agrees(mx,model,rows):
    size = 32*((max(len(row[-1]) for row in rows)+31)//32)
    tokens = np.full((len(rows),size),BOS,np.int32)
    ix,positions = [],[]
    for j,(_,_,length,seq) in enumerate(rows):
        tokens[j,:len(seq)] = seq
        ix.extend([j]*(len(seq)-length))
        positions.extend(range(length-1,len(seq)-1))
    states,_ = model.hidden(mx.array(tokens[:,:-1]))
    selected = states[mx.array(ix),mx.array(positions)]
    predicted = []
    for i in range(0,len(ix),256):
        logits = selected[i:i+256] @ model.embed.weight.astype(model.dtype).T
        predicted.extend(logits.argmax(axis=1).tolist())
    matches = np.asarray(predicted)==tokens[ix,np.array(positions)+1]
    passed = np.ones(len(rows),bool)
    np.logical_and.at(passed,ix,matches)
    return passed


def spec():
    return dict(sample=SAMPLE,parent=PARENT,source=digest(Path(__file__)),
                curriculum=digest(prepare.HERE/"curriculum.json"))


def collect():
    if PATH.exists():
        raise FileExistsError(PATH)
    rows = sample()
    counts = Counter()
    correct = []
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_memory_limit(4*1024**3)
        mx.set_cache_limit(256*1024**2)
        model = parent().language
        for i in range(0,len(rows),16):
            if i%1024==0:
                print(i,planner.before_load().status,flush=True)
            group = rows[i:i+16]
            for ok,(index,k,*_) in zip(agrees(mx,model,group),group,strict=True):
                if ok:
                    correct.append(index)
                    counts[k]+=1
    info = dict(spec=spec(),counts=counts,indices=sorted(correct))
    with PATH.open("x") as f:
        json.dump(info,f,sort_keys=True)
    print(counts,digest(PATH))


def load():
    if digest(PATH)!=(prepare.HERE/"protection.sha256").read_text().strip():
        raise ValueError("Protection data mismatch")
    info = json.loads(PATH.read_text())
    if info["spec"]!=spec() or sum(info["counts"].values())!=len(set(info["indices"])):
        raise ValueError("Protection sample mismatch")
    return set(info["indices"])


if __name__=="__main__":
    collect()
