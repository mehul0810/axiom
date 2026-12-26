"""One fixed continuation of the verified base, with prompt-only boundary supervision."""
from importlib.metadata import version
import json
from pathlib import Path
from random import Random
import shutil
import tempfile
import time

from axiom_resources import Planner, model_session
from evals.nano12_controls import save
from model.nano.data import ROOT
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest
from model.nano16.language_data import masked
from model.nano18.train import validation
from model.nano19.train import rate, PEAK as OLD_PEAK
from model.nano20 import pretrain
from model.nano21 import runtime as base
from model.nano23 import runtime as prior
from . import prepare

FIT = prepare.RUN/"joint"
PIN = prepare.HERE/"fit.json"
SEED, EPOCHS, BATCH, PEAK = 24021, 2, 32, 0.00011
WEIGHTS, READER = base.WEIGHTS,"boundaries.safetensors"


def identity():
    parent = prior.verify()
    paths = [Path(__file__),prepare.HERE/"network.py",prepare.DATA/"manifest.json",prior.PIN]
    paths += [ROOT/"model"/p for p in ("nano16/language_data.py","nano18/train.py",
              "nano19/train.py","nano20/pretrain.py","nano_lab/engine.py","nano_lab/encoding.py")]
    return dict(parent=parent["identity"]["parent"],seed=SEED,epochs=EPOCHS,batch=BATCH,peak=PEAK,
                mlx=version("mlx"),sources={str(p.relative_to(ROOT)):digest(p) for p in paths})


def schedule(rows):
    rng = Random(SEED)
    for epoch in range(EPOCHS):
        ordered = list(range(len(rows)))
        rng.shuffle(ordered)
        ordered.sort(key=lambda i:len(rows[i][0]))
        batches = [ordered[i:i+BATCH] for i in range(0,len(ordered),BATCH)]
        rng.shuffle(batches)
        for group in batches:
            yield epoch,group


def verify():
    pin = json.loads(PIN.read_text())
    _,meta = prepare.read()
    count = meta["inventory"]["train"]
    if (pin["data"]!=meta or pin["identity"]!=identity() or pin["targets"]!=EPOCHS*count["targets"]
            or pin["steps"]!=EPOCHS*((count["rows"]+BATCH-1)//BATCH)
            or pin["files"]!={p:digest(FIT/p) for p in (WEIGHTS,READER)}):
        raise ValueError("Base, inputs or weights changed")
    return pin


def fit(mx,nn,planner,folder,pool):
    from .network import Trainer
    rows = list(prepare.encode(pool["train"]))
    dev = [(kind,q,a) for kind,_,q,a,_,_ in pool["dev"]]
    tok = Tokenizer()
    trainer = Trainer(base.EXPORT/base.WEIGHTS,SEED)
    model = trainer.net.language
    original = pretrain.state(mx,model)
    before = validation(mx,nn,model,dev,tok)
    print("Original raw development",before,flush=True)
    updates = list(schedule(rows))
    start = time.monotonic()
    targets = 0
    for step,(epoch,indices) in enumerate(updates,1):
        if step%16==1:
            planner.before_load()
        ids,labels = zip(*(rows[i] for i in indices))
        x,mask = masked(ids)
        lr = rate(step,len(updates))*PEAK/OLD_PEAK
        loss = trainer.step(x,mask,labels,lr)
        targets += int(mask.sum())
        if step==1 or step%100==0 or step==len(updates):
            print("Epoch",epoch+1,"step",step,"of",len(updates),"loss",round(loss,4),
                  "answer tokens",targets,flush=True)
    elapsed = time.monotonic()-start
    if trainer.opt.step.item()!=len(updates) or targets!=EPOCHS*sum(len(r)-y[0]-1 for r,y in rows):
        raise ValueError("Lost examples or supervised tokens")
    after = validation(mx,nn,model,dev,tok)
    print("Updated raw development",after,flush=True)
    pretrain.checkpoint(mx,model,original,folder/WEIGHTS)
    reader = trainer.net.reader
    if not all(mx.isfinite(w).all().item() for w in (reader.key.weight,reader.query.weight)):
        raise ValueError("Invalid span weights")
    reader.save_weights(str(folder/READER))
    return dict(steps=len(updates),targets=targets,seconds=elapsed,before=before,after=after,
                files={p:digest(folder/p) for p in (WEIGHTS,READER)})


def main():
    if PIN.exists() or FIT.exists() or shutil.disk_usage(prepare.RUN).free<3*1024**3:
        raise RuntimeError("Existing fit or insufficient space")
    prepare.controls.controls()
    start = identity()
    pool,meta = prepare.read()
    planner = Planner("eco")
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as tmp:
        folder = Path(tmp)/"joint"
        folder.mkdir()
        with model_session("training",planner=planner):
            import mlx.core as mx
            import mlx.nn as nn
            mx.set_default_device(mx.gpu)
            result = fit(mx,nn,planner,folder,pool)
        if identity()!=start or prepare.read()[1]!=meta:
            raise ValueError("Training inputs changed")
        folder.rename(FIT)
    save(PIN,dict(identity=start,data=meta,**result))
    verify()


if __name__=="__main__":
    main()
