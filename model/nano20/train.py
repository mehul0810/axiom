"""Train the verified instruction mix while continuing to predict natural text."""
from importlib.metadata import version
import json
from pathlib import Path
from random import Random
import tempfile

from axiom_resources import Planner,model_session
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest
from model.nano16.language_data import masked
from model.nano18.train import validation
from model.nano_lab import engine
from . import corpus,prepare,pretrain

DEST = corpus.RUN/"fit"
PEAK = .00008
EPOCHS = 2
PROSE = 1536


def language_record(spec):
    report = json.loads((pretrain.DEST/"meta.json").read_text())
    pretrain.parent.verify()
    fit = report["fit"]
    if (report["data"]!=spec or report["sources"]!=pretrain.sources()
            or report["parent"]!=digest(pretrain.parent.PIN) or report["mlx"]!=version("mlx")
            or fit["sha256"]!=digest(pretrain.DEST/pretrain.WEIGHTS)
            or fit["targets"]!=spec["targets"][corpus.FILES[0]]
            or fit["after"]["loss"]>=fit["before"]["loss"]):
        raise ValueError("Unverified or unsuccessful prose continuation")
    return report


def objective(dev):
    return sum(dev[k]["loss"] for k in ("prose","instruction","program","passage","earlier"))/5


def validate(mx,nn,net,dev,text,tok):
    stats = {"prose":pretrain.measure(mx,net,text)}
    for k in ("instruction","program","passage","earlier"):
        subset = [r for r in dev if (r[0] in prepare.QUOTAS if k=="earlier" else r[0]==k)]
        stats[k] = validation(mx,nn,net,subset,tok)
    stats["loss"] = objective(stats)
    return stats


def blocks(turns,prose,epoch):
    rng = Random(2100+epoch)
    parts = [(masked,b) for b in pretrain.groups(turns,2110+epoch)]
    parts.extend((pretrain.batch,b) for b in pretrain.groups(rng.sample(prose,PROSE),2120+epoch))
    rng.shuffle(parts)
    return parts


def fit(mx,nn,planner,turns,dev,prose,text,folder):
    tok = Tokenizer()
    trainer = engine.Projected()
    net = trainer.net
    net.load_weights(str(pretrain.DEST/pretrain.WEIGHTS),strict=True)
    original = pretrain.state(mx,net)
    before = validate(mx,nn,net,dev,text,tok)
    print("After prose",before,flush=True)
    steps = targets = 0
    epochs = []
    total = EPOCHS*len(blocks(turns,prose,1))
    for i in range(1,EPOCHS+1):
        for make,group in blocks(turns,prose,i):
            if steps%20==0:
                planner.before_load()
            steps+=1
            x,m = make(group)
            targets+=int(m.sum())
            loss = trainer.step(x,m,pretrain.base.rate(steps,total)*PEAK/pretrain.base.PEAK)
            if steps%100==0 or steps==1:
                print("Step",steps,"of",total,"targets",targets,"loss",loss,flush=True)
        metrics = validate(mx,nn,net,dev,text,tok)
        print("Epoch",i,metrics,flush=True)
        sha = pretrain.checkpoint(mx,net,original,folder/f"epoch-{i}.safetensors")
        epochs.append(dict(epoch=i,sha256=sha,dev=metrics))
    if steps!=total or steps!=trainer.opt.step.item():
        raise ValueError("Short training run")
    best = min(epochs,key=lambda e:e["dev"]["loss"])
    return dict(steps=steps,targets=targets,peak=PEAK,batch=pretrain.BATCH,language_rows=PROSE,
                initial=before,epochs=epochs,selected=best["epoch"])


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    prose,text,spec = corpus.load()
    prior = language_record(spec)
    turns,dev,data = prepare.load()
    code = digest(Path(__file__))
    planner = Planner("eco")
    with tempfile.TemporaryDirectory(dir=corpus.RUN) as tmp:
        folder = Path(tmp)/"fit"
        folder.mkdir()
        with model_session("training",planner=planner):
            import mlx.core as mx
            import mlx.nn as nn
            mx.set_default_device(mx.gpu)
            result = fit(mx,nn,planner,turns,dev,prose,text,folder)
        if (code!=digest(Path(__file__)) or prepare.sources()!=data["sources"]
                or prior!=language_record(spec) or data!=json.loads((prepare.DATA/"manifest.json").read_text())):
            raise ValueError("Changed fit inputs")
        report = dict(prose=prior,lessons=data,code=code,fit=result)
        (folder/"meta.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
        folder.rename(DEST)
    print("Selected epoch",result["selected"])


if __name__=="__main__":
    main()
