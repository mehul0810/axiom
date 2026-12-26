"""Opt-in, single-pass last-block update. Keep all released weights untouched."""
from collections import Counter
from importlib.metadata import version
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np

from axiom_resources import Planner,model_session
from model.nano import __main__ as nano
from model.nano.data import BASE,ROOT
from model.nano.tokenizer import ASSISTANT,BOS,EOS,USER,Tokenizer
from model.nano11.sources import digest
from model.nano12.runtime import generate
from model.nano15 import protection,runtime
from . import language_data as data

TRIAL = BASE/"experiment16"/"language"
FILE = "last.safetensors"
RATE = 0.00015


def apply_trial(language,sha256,folder=TRIAL):
    """Only the last transformer block changes. Its digest must be supplied externally."""
    if digest(folder/FILE)!=sha256:
        raise ValueError("Unexpected language trial")
    language.layers[-1].load_weights(str(folder/FILE),strict=True)


def update_block(mx,model,turns,planner):
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    block = model.layers[-1]
    initial = dict(tree_flatten(block.parameters()))
    opt = optim.AdamW(RATE,weight_decay=.01)
    opt.init(block.trainable_parameters())

    def loss(tokens,b,t):
        hidden,_ = model.hidden(tokens[:,:-1])
        selected = hidden[b,t]
        logits = selected @ model.embed.weight.astype(model.dtype).T
        return nn.losses.cross_entropy(logits.astype(mx.float32),tokens[b,t+1]).mean()

    # Only differentiate and optimize the last block, even though hidden()
    # traverses the complete frozen prefix.
    grad = nn.value_and_grad(block,loss)
    losses = []
    for i,(tokens,mask) in enumerate(data.batches(turns)):
        if i%16==0:
            planner.before_load()
        value,g = grad(mx.array(tokens),*map(mx.array,np.nonzero(mask)))
        g,norm = optim.clip_grad_norm(g,1.)
        opt.update(block,g)
        mx.eval(value,norm,block.parameters(),opt.state)
        if not math.isfinite(value.item()+norm.item()):
            raise ArithmeticError("Nonfinite language update")
        losses.append(value.item())
        if (i+1)%32==0:
            print("Language step",i+1,"mean loss",sum(losses[-32:])/32,flush=True)
    final = dict(tree_flatten(block.parameters()))
    if not all(mx.isfinite(a).all().item() for a in final.values()):
        raise ArithmeticError("Nonfinite language weights")
    changed = sum(not mx.array_equal(initial[k],a).item() for k,a in final.items())
    if changed==0 or opt.step.item()*data.BATCH!=len(turns):
        raise ValueError("Incomplete language training")
    return dict(updates=opt.step.item(),changed_tensors=changed,parameters=sum(a.size for a in final.values()),
                lr=RATE,first_loss=losses[0],last_loss=losses[-1])


def familiar(tok):
    from evals.nano13_retention import turns
    rows = []
    for i,(kind,q,a) in enumerate(turns(tok)):
        prefix = [BOS,USER,*tok.encode(q),ASSISTANT]
        row = prefix+tok.encode(a)+[EOS]
        if len(row)>2048:
            raise ValueError("Overlong retention example")
        rows.append((i,kind,len(prefix),row))
    if len(rows)!=1792:
        raise ValueError("Wrong number of familiar turns")
    return sorted(rows,key=lambda r:len(r[-1]))


def evaluate(mx,net,tok,rows,planner):
    # The familiar proxy tests the language path alone, including EOS. It can
    # veto a candidate but cannot establish full first-response retention.
    exact = set()
    for i in range(0,len(rows),16):
        if i%256==0:
            planner.before_load()
        batch = rows[i:i+16]
        match = protection.agrees(mx,net.language,batch)
        exact.update(r[0] for r,passed in zip(batch,match,strict=True) if passed)
    dev = set()
    for i,(kind,prompt,answer) in enumerate(data.development()):
        if planner(96).check().max_tokens<96:
            raise ValueError("Insufficient language development budget")
        ids = nano.prompt_ids(tok,prompt,96)
        if generate(mx,net,tok,ids,96)==(answer,True):
            dev.add((kind,i))
    return exact,dev


def delta(before,after):
    return dict(before=len(before),after=len(after),gains=len(after-before),losses=len(before-after))


def main():
    from . import prepare
    if TRIAL.exists():
        raise FileExistsError(TRIAL)
    tok = Tokenizer()
    sources = [Path(__file__),Path(data.__file__),Path(prepare.__file__),Path(protection.__file__)]
    hashes = [digest(p) for p in sources]
    turns,stats = data.collect(tok,*prepare.screen())
    print("Language sample",stats,flush=True)
    rows = familiar(tok)
    meta = runtime.verify()
    pin = json.loads((runtime.HERE/"candidate.json").read_text())
    if meta["sha256"]!=pin["weights"] or meta["spec"]!=pin["spec"]:
        raise ValueError("Wrong parent")
    planner = Planner("eco")
    TRIAL.parent.mkdir(exist_ok=True,parents=True)
    with model_session("training",planner=planner),tempfile.TemporaryDirectory(dir=TRIAL.parent) as tmp:
        import mlx.core as mx
        mx.set_memory_limit(5*1024**3)
        mx.set_cache_limit(512*1024**2)
        net = runtime.load(runtime.EXPORT,meta)
        before,dev0 = evaluate(mx,net,tok,rows,planner)
        print("Original familiar proxy",len(before),"development",len(dev0),flush=True)
        start = time.monotonic()
        train = update_block(mx,net.language,turns,planner)
        elapsed = time.monotonic()-start
        folder = Path(tmp)/"trial"
        folder.mkdir()
        net.language.layers[-1].save_weights(str(folder/FILE))
        sha = digest(folder/FILE)
        # Reload the serialized block over a pristine language model.
        del net
        net = runtime.load(runtime.EXPORT,meta)
        apply_trial(net.language,sha,folder)
        after,dev1 = evaluate(mx,net,tok,rows,planner)
        report = dict(parent=meta["sha256"],sha256=sha,mlx=version("mlx"),seconds=elapsed,
                      data=stats,training=train,sources={str(p.relative_to(ROOT)):h
                                                       for p,h in zip(sources,hashes,strict=True)},
                      familiar_proxy=dict(total=len(rows),**delta(before,after)),
                      development=dict(total=len(list(data.development())),cap=96,**delta(dev0,dev1),
                                       gained=Counter(k for k,_ in dev1-dev0),
                                       lost=Counter(k for k,_ in dev0-dev1)))
        if hashes!=[digest(p) for p in sources] or runtime.verify()!=meta or TRIAL.exists():
            raise ValueError("Trial dependencies changed or destination occupied")
        (folder/"meta.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
        folder.rename(TRIAL)
        print(json.dumps(report,sort_keys=True))


if __name__=="__main__":
    main()
