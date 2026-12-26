"""Continue one shared trunk. Branch once for the matched arithmetic ablation."""
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from axiom_resources import Planner, model_session
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest
from model.nano26.train import dev_rows
from model.nano28 import runtime as parent
from model.nano_lab import curriculum, storage
from . import prepare

FIT = prepare.RUN/"fit"
MODEL,PIN = FIT/"residual.safetensors",prepare.HERE/"fit.json"
ARMS = ("answers","structured")
GRID = (-2.,0.,.15,.35,.55,.7,.8,.9,.95,.99,1.)


def identity():
    root = prepare.ROOT
    sources = [root/("model/"+m+".py") for m in ("nano_lab/extension","nano_lab/curriculum",
               "nano_lab/budget","nano_lab/engine","nano_lab/encoding","nano/engine","nano/model",
               "nano26/train","nano28/runtime","nano/tokenizer","nano21/apple")]
    sources.extend([root/"model/nano/vocab.json",root/"model/nano/config.json"])
    return dict(parent=parent.verify()["weights"],mlx=version("mlx"),
                files=prepare.prior.prior.old.files(sources+[Path(__file__),prepare.PIN,parent.PIN,
                                                         Path(prepare.__file__)]))


def best(trials):
    if [(r["arm"],r["margin"]) for r in trials]!=[(a,m) for a in ARMS for m in GRID]:
        raise ValueError("Incomplete development selection")
    return min(trials,key=lambda r:(r["lost"]!=0,-r["pairs"],-r["correct"],r["lost"],r["loss"]))


def study(base,layer,planner,tok,data,arm):
    out = []
    groups = ("dev","guard","code_dev")
    metrics = {k:curriculum.decisions(base,layer,planner,dev_rows(tok,data[k])) for k in groups}
    for margin in (None,*GRID):
        rows = {}
        for k,values in metrics.items():
            original = curriculum.summarize(values,None)[0]
            hits,loss,changes = curriculum.summarize(values,margin)
            rows[k] = dict(correct=len(hits),lost=len(original-hits),gained=len(hits-original),
                           loss=loss,changed_tokens=changes)
            if k=="dev":
                pairs = sum(i in hits and i+1 in hits for i in range(0,len(data[k]),2))
        totals = {f:sum(r[f] for r in rows.values()) for f in ("correct","lost","gained","loss")}
        out.append(dict(arm=arm,margin=margin,pairs=pairs,groups=rows,**totals))
    return out


def experiment(data,planner,stage):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from model.nano_lab.extension import Fit, Extended
    from evals.nano20_language import measure
    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(7*1024**3)
    mx.set_cache_limit(512*1024**2)
    base,tok = parent.load(raw=True),Tokenizer()
    mx.random.seed(2905)
    fit = Fit(base)
    run = {}
    prose = prepare.prior.encode_prose(data["prose"],tok)
    phase = curriculum.phase
    run["text"] = phase(fit,planner,tok,"text",prose,seed=2906,size=12,rate=.0005,causal=True)
    run["language"] = phase(fit,planner,tok,"language",data["train_language"],seed=2907,size=32,rate=.00035)
    run["code"] = phase(fit,planner,tok,"code",data["train_code"],seed=2908,size=16,rate=.00025)
    start = tree_flatten(fit.net.layer.parameters())
    total = sum(p.size for _,p in start)
    turns = data["arithmetic"]+data["drills"]+data["replay"]
    labels = data["aux"]+[[-1]*3]*(len(turns)-len(data["aux"]))
    layers,trials = {},[]
    for arm in ARMS:
        mx.random.seed(2909)
        fit = Fit(base,start,auxiliary=arm=="structured")
        run[arm] = phase(fit,planner,tok,arm,turns,seed=2910,size=32,rate=.00025,labels=labels)
        layers[arm] = fit.net.layer
        scores = study(base,layers[arm],planner,tok,data,arm)
        if trials and original["groups"]!=scores[0]["groups"]:
            raise ValueError("Starter model changed between trials")
        original = scores[0]
        trials.extend(scores[1:])
        for r in scores:
            print(arm,r["margin"],r["correct"],r["pairs"],r["lost"],round(r["loss"],4),flush=True)
    audit = json.loads(prepare.PIN.read_text())["audit"]
    if (run["text"]["targets"]!=audit["prose"] or any(run["language"]["targets"]+
            run["code"]["targets"]+run[k]["targets"]!=audit["supervised"] for k in ARMS)):
        raise ValueError("Changed target budget")
    winner = best(trials)
    layer = layers[winner["arm"]]
    net = Extended(base,layer,winner["margin"])
    for name,stats in winner["groups"].items():
        rows = dev_rows(tok,data[name])
        before = measure(mx,base,rows,planner)
        after = measure(mx,net,rows,planner)
        if (len(after),len(before-after),len(after-before))!=(stats["correct"],stats["lost"],stats["gained"]):
            raise ValueError("Development replay mismatch")
    layer.save_weights(str(stage/MODEL.name))
    return dict(run=run,added=total,params=base.count()+total,peak=mx.get_peak_memory(),best=winner,
                before=original["groups"],trials=trials,weights=digest(stage/MODEL.name))


def read():
    record = json.loads(PIN.read_text())
    if (identity()!=record["identity"] or record["weights"]!=digest(MODEL)
            or record!=json.loads((FIT/"record.json").read_text()) or best(record["trials"])!=record["best"]):
        raise ValueError("Different training run")
    return record


def main():
    if PIN.exists() or FIT.exists():
        raise FileExistsError(FIT)
    stamp = identity()
    data = prepare.read()
    inputs = {k:data[k] for k in ("prose","train_language","train_code","replay","arithmetic",
                                   "drills","aux","dev","guard","code_dev")}
    del data
    storage.require_space(prepare.RUN,128*1024**2)
    planner = Planner("eco")
    with TemporaryDirectory(dir=prepare.RUN) as folder:
        stage = Path(folder)/"selected"
        stage.mkdir()
        with model_session("training",planner=planner):
            record = dict(identity=stamp,**experiment(inputs,planner,stage))
        if identity()!=stamp:
            raise ValueError("Changed training inputs")
        (stage/"record.json").write_text(json.dumps(record))
        stage.rename(FIT)
    prepare.save(PIN,record)
    read()
    print("Selected",record["best"],flush=True)


if __name__=="__main__":
    main()
