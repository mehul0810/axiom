"""Full language-model adaptation. Save every epoch and choose on development only."""
from importlib.metadata import version
import json
import math
from pathlib import Path
from random import Random
import tempfile

from axiom_resources import Planner,model_session
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest
from model.nano16.language_data import masked
from model.nano18 import guard,runtime as prior
from model.nano18.train import validation
from model.nano_lab import engine
from . import prepare

DEST = prepare.RUN/"fit"
EPOCHS = 4
BATCH = 24
PEAK = .00011


def sources():
    files = ("train.py","prepare.py","sequential_data.py","sequences.py","code_data.py",
             "composer.py","trace.py","trace_data.py")
    paths = [prepare.HERE/f for f in files]
    for module,names in {
            "nano":["engine","model","tokenizer"],"nano11":["lessons","sources","prepare"],
            "nano16":["language_data"],"nano_lab":["encoding","engine"],
            "nano18":["train","call_data","program_data","prepare","programs"]}.items():
        paths.extend(prepare.HERE.parent/module/(n+".py") for n in names)
    return {str(f.relative_to(prepare.HERE.parent)):digest(f) for f in paths}


def batches(turns,epoch):
    rng = Random(prepare.SEED+epoch)
    ordered = list(turns)
    rng.shuffle(ordered)
    ordered.sort(key=len)
    offsets = list(range(0,len(turns),BATCH))
    rng.shuffle(offsets)
    for k in offsets:
        yield masked(ordered[k:k+BATCH])


def initialize(model):
    """Load the exact 1.8 LM without copying any of the old routing heads."""
    import mlx.nn as nn
    guard.verify()
    engine.initialize(model)
    tail = nn.Module()
    tail.layers = model.layers[-2:]
    tail.norm = model.norm
    tail.load_weights(str(prior.EXPORT/prior.HEAD),strict=True)


def rate(step,total):
    warm = min(60,max(1,total//12))
    progress = max(0,(step-warm)/max(1,total-warm))
    return PEAK*min(1.,step/warm)*(.15+.85*(1+math.cos(math.pi*progress))/2)


def fit(mx,nn,turns,dev,tok,folder,planner):
    from mlx.utils import tree_flatten
    trainer = engine.Projected()
    model = trainer.net
    initialize(model)
    mx.eval(model.parameters())
    initial = dict(tree_flatten(model.parameters()))
    before = validation(mx,nn,model,dev,tok)
    print("Initial",before,flush=True)
    epochs = []
    step = 0
    total = math.ceil(len(turns)/BATCH)*EPOCHS
    for epoch in range(1,EPOCHS+1):
        losses = []
        for batch,mask in batches(turns,epoch):
            if step%24==0:
                planner.before_load()
            step+=1
            losses.append(trainer.step(batch,mask,rate(step,total)))
            if step%100==0:
                print("Step",step,"of",total,"recent loss",round(sum(losses[-100:])/len(losses[-100:]),5),flush=True)
        metrics = validation(mx,nn,model,dev,tok)
        print("Epoch",epoch,metrics,flush=True)
        final = dict(tree_flatten(model.parameters()))
        if any(not mx.isfinite(v).all().item() or mx.array_equal(initial[k],v).item()
               for k,v in final.items()):
            raise ArithmeticError("Unchanged or invalid language tensor")
        dest = folder/f"epoch-{epoch}.safetensors"
        model.save_weights(str(dest))
        epochs.append(dict(epoch=epoch,step=step,mean_batch_loss=sum(losses)/len(losses),
                           dev=metrics,sha256=digest(dest)))
    selected = min(epochs,key=lambda e:e["dev"]["loss"])
    if (step!=total or trainer.opt.step.item()!=total or model.count()!=65389057
            or not selected["dev"]["loss"]<before["loss"]
            or sum(selected["dev"]["exact"].values())<=sum(before["exact"].values())):
        raise ValueError("Incomplete fit or no development improvement")
    return dict(initial=before,epochs=epochs,selected=selected["epoch"],parameters=model.count(),
                tensors=len(initial),updates=step,peak_rate=PEAK,batch=BATCH)


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    prepare.RUN.mkdir(parents=True,exist_ok=True)
    tok = Tokenizer()
    parent = digest(prior.PIN)
    frozen = sources()
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as tmp:
        folder = Path(tmp)/"trial"
        folder.mkdir()
        turns,dev,data = prepare.collect(folder,tok)
        print("Verified",data["groups"],"tokens",data["tokens"],"targets",data["targets"],flush=True)
        planner = Planner("eco")
        with model_session("training",planner=planner):
            import mlx.core as mx
            import mlx.nn as nn
            mx.set_default_device(mx.gpu)
            result = fit(mx,nn,turns,dev,tok,folder,planner)
        if sources()!=frozen or parent!=digest(prior.PIN) or not guard.verify():
            raise ValueError("Training sources changed")
        report = dict(mlx=version("mlx"),sources=frozen,parent=parent,data=data,training=result)
        (folder/"meta.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
        folder.rename(DEST)


if __name__=="__main__":
    main()
