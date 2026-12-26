"""Train only the new output parameters and verify the original model tensor by tensor."""
from collections import Counter
from importlib.metadata import version
import json
import math
import random
from pathlib import Path
import tempfile
import time

import numpy as np

from axiom_resources import Planner, model_session
from model.nano.tokenizer import Tokenizer
from model.nano11 import train as old
from model.nano11.sources import digest
from model.nano_lab.engine import initialize
from . import prepare, runtime, spans

BATCH = 64
EPOCHS = 3
STEPS = sum(prepare.QUOTAS.values())//BATCH
TOTAL = STEPS*EPOCHS
STATES = prepare.RUN/"states"


def signature():
    return dict(files=runtime.files(),parent=runtime.PARENT_SHA,mlx=version("mlx"),
                curriculum=digest(prepare.HERE/"curriculum.json"),trainer=digest(prepare.HERE/"train.py"),
                batch=BATCH,epochs=EPOCHS,total=TOTAL)


def batches():
    """Balance copy and generation in each batch while limiting wasted padding."""
    from .pointer import MAX_WORDS
    groups = [[],[]]
    for kind,q,a in prepare.load():
        row = spans.features(q)
        copy = kind in prepare.COPY
        label = spans.target(q,a,row[0]) if copy else (-1,-1)
        if label[1]-label[0]>=MAX_WORDS:
            raise ValueError("Span outside supported range")
        groups[int(copy)].append(((range(len(row[0])),row[1],row[2]),label))
    if any(len(g)!=STEPS*BATCH//2 for g in groups):
        raise ValueError("Unbalanced training data")
    for g in groups:
        g.sort(key=lambda item:len(item[0][0]))
    result = []
    for i in range(0,len(groups[0]),BATCH//2):
        rows = groups[0][i:i+BATCH//2]+groups[1][i:i+BATCH//2]
        features,labels = zip(*rows)
        result.append((*spans.batch(features),np.array(labels,np.int32)))
    return result


def loss(head,words,flags,mask,labels):
    import mlx.core as mx
    import mlx.nn as nn
    from .pointer import MAX_WORDS
    gate,scores = head(words,flags,mask)
    pos = (labels[:,0]>=0).astype(mx.float32)
    choose = nn.losses.binary_cross_entropy(gate,pos,reduction="none")
    left,right = mx.maximum(labels[:,0],0),mx.maximum(labels[:,1],0)
    span = nn.losses.cross_entropy(scores,left*MAX_WORDS+right-left)
    return (choose*(2-pos)+pos*span).mean()


class Engine:
    def __init__(self):
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from .pointer import Head
        mx.random.seed(prepare.SEED)
        self.net = net = Head()
        self.opt = opt = optim.AdamW(.002,weight_decay=.02)
        opt.init(net.trainable_parameters())
        mx.eval(net.parameters(),opt.state)
        grad = nn.value_and_grad(net,loss)
        state = [net.state,opt.state]

        def update(words,flags,mask,targets,lr):
            opt.learning_rate = lr
            value,g = grad(net,words,flags,mask,targets)
            g,norm = optim.clip_grad_norm(g,1.)
            opt.update(net,g)
            return value,norm
        self.update = mx.compile(update,inputs=state,outputs=state)

    def step(self,data,i):
        import mlx.core as mx
        words,flags,mask,labels = data
        # Mask lexical IDs independently of spelling features to exercise new names.
        drop = (np.random.default_rng(prepare.SEED+i).random(words.shape)<.42) & (flags[:,:,2]>0)
        ids = np.where(drop,0,words)
        lr = .0015*min((i+1)/80,1.)*(.55+.45*math.cos(math.pi*i/TOTAL))
        value,norm = self.update(*map(mx.array,(ids,flags,mask,labels)),mx.array(lr,mx.float32))
        mx.eval(value,norm,self.net.parameters(),self.opt.state)
        if not math.isfinite(value.item()+norm.item()):
            raise ValueError("Nonfinite update")
        return value.item()


def development(net):
    from .pointer import decision
    import mlx.core as mx
    positives = json.loads((prepare.HERE/"development.json").read_text())
    arrays = old.checked_data(json.loads((old.HERE/"experiment.json").read_text()))
    counts = Counter()
    net.eval()

    def predict(text):
        row = spans.features(text)
        if row is None:
            return None
        start,end = decision(net(*map(mx.array,spans.batch([row]))))[0].tolist()
        if start<0:
            return None
        return text[row[0][start].start():row[0][end].end()]

    for item in positives:
        counts[item["variant"]] += int(predict(item["prompt"])==item["answer"])
    for _,prompt in prepare.earlier_dev(Tokenizer(),arrays):
        counts["false_copy"] += int(predict(prompt) is not None)
        counts["rehearsal"] += 1
    net.train()
    return dict(counts)


def verify_parent(net):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from model.nano.model import Decoder
    original = Decoder("fp16")
    initialize(original)
    current = dict(tree_flatten(net.language.parameters()))
    reference = dict(tree_flatten(original.parameters()))
    if (current.keys()!=reference.keys() or any(current[k].dtype!=w.dtype or
            not mx.array_equal(current[k],w).item() for k,w in reference.items())):
        raise ValueError("Language tensors changed")
    return len(reference)


def publish(engine,meta):
    from model.nano import checkpoint
    from model.nano.model import Decoder
    from .pointer import Decoder as SpanDecoder
    from types import SimpleNamespace
    language = Decoder("fp16")
    initialize(language)
    model = SpanDecoder(language,engine.net)
    export = dict(meta,params=model.count(),head_params=meta["params"])
    with tempfile.TemporaryDirectory(dir=runtime.EXPORT.parent) as tmp:
        folder = Path(tmp)/"staged"
        checkpoint.publish(folder,SimpleNamespace(net=model,opt=engine.opt),export)
        final = runtime.verify(folder)
        tensors = verify_parent(runtime.load(folder,final))
        if runtime.EXPORT.exists():
            raise FileExistsError(runtime.EXPORT)
        folder.rename(runtime.EXPORT)
    print("Verified parent tensors",tensors,"export",final["sha256"],flush=True)


def train():
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from model.nano import checkpoint
    if runtime.EXPORT.exists():
        raise FileExistsError(runtime.EXPORT)
    data = batches()
    planner = Planner("eco")
    with model_session("training",planner=planner):
        mx.set_memory_limit(6*1024**3)
        mx.set_cache_limit(512*1024**2)
        engine = Engine()
        spec = signature()
        STATES.mkdir(parents=True,exist_ok=True)
        meta = dict(spec=spec,params=sum(p.size for _,p in tree_flatten(engine.net.parameters())),
                    elapsed=0.,pauses=0,validation=[])
        if any(STATES.glob("step-*.json")):
            meta = checkpoint.restore(STATES,engine,spec)
        start = int(engine.opt.step.item())
        if (start!=len(meta["validation"])*STEPS or start>TOTAL
                or [v["step"] for v in meta["validation"]]!=list(range(STEPS,start+1,STEPS))):
            raise ValueError("Invalid saved epoch")
        for epoch in range(start//STEPS,EPOCHS):
            order = list(range(STEPS))
            random.Random(prepare.SEED+epoch).shuffle(order)
            losses = []
            tick = time.monotonic()
            for j,b in enumerate(order):
                if j%100==0:
                    planner.before_load()
                losses.append(engine.step(data[b],epoch*STEPS+j))
            meta["elapsed"] += time.monotonic()-tick
            rec = dict(step=int(engine.opt.step.item()),loss=sum(losses)/len(losses),
                       dev=development(engine.net))
            meta["validation"].append(rec)
            print(json.dumps(rec),flush=True)
            checkpoint.save(STATES,engine,meta)
        if int(engine.opt.step.item())!=TOTAL:
            raise ValueError("Incomplete training")
        publish(engine,meta)


if __name__=="__main__":
    train()
