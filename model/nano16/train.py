"""Three offline rounds. Predictions choose practice, never the labels."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random
import tempfile

import numpy as np

from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest,normal
from model.nano15 import runtime as base
from . import induce,lessons,prepare,story

SEED = 1607
ROUNDS = 3
POOL = 4096
CHOOSE = 1024
ANCHORS = 2048
REPLAY = 512
DEST = prepare.RUN/"final"


def transitions():
    # Same digit and carry argmaxes as the frozen MLX head. CPU training
    # never needs a language-model forward pass or access to Metal.
    from safetensors import safe_open
    meta = base.verify()
    if meta["sha256"]!=json.loads((base.HERE/"candidate.json").read_text())["weights"]:
        raise ValueError("Unexpected base")
    with safe_open(base.EXPORT/"model.safetensors",framework="numpy") as f:
        scores = f.get_tensor("head.cells.weight")
    digits = np.where(scores.max(axis=1)>0,scores[:,:10].argmax(axis=1),-1)
    return np.stack([digits,scores[:,10:].argmax(axis=1)],axis=1).tolist()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def sample(groups, count, screen, seen, tok):
    rows = []
    for i,group in enumerate(groups):
        if i>=count*16:
            raise ValueError("Cannot meet verified curriculum quota")
        forms = {prepare.shape(q) for q,_,_ in group}
        if len(forms)!=len(group) or forms & seen:
            continue
        if any(screen.matches(normal(v)) for q,_,a in group for v in (q,a)):
            continue
        if len(group)>1 and (len({a for _,_,a in group})!=len(group)
                           or len({tuple(p) for _,p,_ in group})!=len(group)):
            raise ValueError("No change to answer or reasoning plan")
        for q,_,a in group:
            if any(tok.decode(tok.encode(v))!=v for v in (q,a)):
                raise ValueError("Invalid text")
        seen.update(forms)
        rows.append(group)
        if len(rows)==count:
            return rows
    raise ValueError("Incomplete verified training pool")


def pack(rows):
    result = []
    for group in rows:
        for row in group:
            x,y = lessons.encoded(row)
            result.append((np.array(x,np.int32),np.array(y,np.int32)))
    return result


def fit(weights, rows, seed):
    order = list(range(len(rows)))
    rng = Random(seed)
    for epoch in range(3):
        rng.shuffle(order)
        for i in order:
            x,y = rows[i]
            diff = story.read(weights,x)
            diff[np.arange(len(y)),y]-=1.
            # Repeated features (including hash collisions) all contribute.
            np.add.at(weights,x,(-.032/(1+epoch))*diff[:,None,:])
    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite update")


def priority(weights,pool):
    """Select pairs with a missed step first, then low true-label confidence."""
    scores = []
    misses = []
    for x,y in pool:
        pred = story.read(weights,x)
        misses.append(bool((pred.argmax(axis=1)!=y).any()))
        scores.append(1.-pred[np.arange(len(y)),y].min())
    missed = np.array(misses).reshape(-1,2).any(axis=1)
    score = np.array(scores).reshape(-1,2).max(axis=1)
    return missed, np.argsort(-(missed+score),kind="stable")


def balanced(fixed,order,pool):
    """Share a random half. Replace the rest by challenged pairs of equal size."""
    shared = fixed[:CHOOSE//2]
    retained = set(shared)
    def size(i):
        return len(pool[2*i][1])
    remaining = Counter(size(i) for i in fixed[len(shared):])
    selected = shared.copy()
    for i in order.tolist():
        if i not in retained and remaining[size(i)]>0:
            selected.append(i)
            remaining[size(i)]-=1
    if len(selected)!=len(fixed) or len(set(selected))!=len(fixed):
        raise ValueError("Incomplete or duplicate challenge selection")
    return selected


def validate(weights,table):
    stats = Counter()
    for _,q,expected in lessons.dev():
        result = story.predict(weights,q,table)
        stats["defer" if result is None else "correct" if result==expected else "wrong"]+=1
    return dict(stats,score=stats["correct"]-2*stats["wrong"])


def sources():
    return {f:digest(prepare.HERE/f) for f in
            ("train.py","prepare.py","induce.py","story.py","lessons.py","program.py")}


def run(folder):
    source = sources()
    rng = Random(SEED)
    tok = Tokenizer()
    table = transitions()
    extra,counts = induce.extend(table)
    exclusions,familiar = prepare.screen()
    dev = {prepare.shape(q) for _,q,_ in lessons.dev()}
    seen = set(dev)
    anchors = sample(([row] for row in lessons.replay()),ANCHORS,exclusions,seen,tok)
    replay = pack(anchors)
    weights = np.zeros((story.BUCKETS,len(story.ACTIONS)),np.float32)
    fit(weights,replay,SEED)
    arms = {"fixed":weights,"adaptive":weights.copy()}
    report = dict(sources=source,seed=SEED,anchors=ANCHORS,anchor_sha256=fingerprint(anchors),
                  excluded=len(exclusions.exact),familiar=len(familiar),
                  initial=validate(weights,table),rounds=[])
    for stage in range(ROUNDS):
        rows = sample(lessons.pairs(rng,stage),POOL,exclusions,seen,tok)
        pool = pack(rows)
        repeat = rng.sample(range(ANCHORS),REPLAY)
        fixed = rng.sample(range(POOL),CHOOSE)
        record = dict(pool_sha256=fingerprint(rows),pairs=POOL,replay=len(repeat))
        for name,model in arms.items():
            misses,order = priority(model,pool)
            selected = fixed if name=="fixed" else balanced(fixed,order,pool)
            batch = [replay[i] for i in repeat]+[pool[2*i+j] for i in selected for j in range(2)]
            fit(model,batch,SEED+stage+1)
            record[name] = dict(pool_misses=int(misses.sum()),selected_misses=int(misses[selected].sum()),
                                selected_sha256=fingerprint(selected),updates=3*len(batch),
                                quantities=sum(len(y) for _,y in batch),dev=validate(model,table))
            (folder/f"{stage}-{name}.json").write_text(json.dumps(dict(pairs=selected,replay=repeat)))
        if record["fixed"]["quantities"]!=record["adaptive"]["quantities"]:
            raise ValueError("Unequal quantity budget")
        print("Round",stage+1,record,flush=True)
        report["rounds"].append(record)
    report["selected"] = max(arms,key=lambda name:record[name]["dev"]["score"])
    report["updates_per_arm"] = 3*(ANCHORS+ROUNDS*(2*CHOOSE+REPLAY))
    report["unique_planner_forms"] = len(seen-dev)
    for name,model in arms.items():
        np.save(folder/f"{name}.npy",model,allow_pickle=False)
    rules = induce.fit(exclusions)
    rules["extra"] = extra
    report["digit_training"] = dict(examples=counts,added_states=len(extra))
    (folder/"rules.json").write_text(json.dumps(rules,sort_keys=True))
    report["reductions"] = rules["training"]
    if sources()!=source:
        raise ValueError("Training source changed")
    report["files"] = {p.name:digest(p) for p in sorted(folder.iterdir())}
    (folder/"meta.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("Selected",report["selected"])


if __name__=="__main__":
    prepare.RUN.mkdir(exist_ok=True,parents=True)
    if DEST.exists():
        raise FileExistsError(DEST)
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as tmp:
        path = Path(tmp)/"learners"
        path.mkdir()
        run(path)
        path.rename(DEST)
