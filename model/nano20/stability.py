"""A fixed development-only interpolation check before the first comparison."""
import json
from pathlib import Path
import tempfile

from axiom_resources import Planner,model_session
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest
from . import corpus,prepare,pretrain,runtime,train

DEST = corpus.RUN/"stability"
SHARES = (10,20,30,40,50)
GROUPS = ("prose","program","instruction","passage")


def select(baseline,trials):
    if [r["percent"] for r in trials]!=list(SHARES):
        raise ValueError("Incomplete stability experiment")
    eligible = [r for r in trials if r["dev"]["earlier"]["loss"]<=baseline["earlier"]["loss"]
                and all(r["dev"][k]["loss"]<baseline[k]["loss"] for k in GROUPS)]
    if eligible:
        return min(eligible,key=lambda r:r["dev"]["loss"])["percent"]
    return 0


def run(mx,nn,planner,folder,checkpoint):
    from mlx.utils import tree_map
    from model.nano.model import Decoder
    old = Decoder("fp16")
    old.load_weights(str(runtime.prior.EXPORT/runtime.WEIGHTS),strict=True)
    tuned = Decoder("fp16")
    tuned.load_weights(str(checkpoint),strict=True)
    combined = Decoder("fp16")
    tok = Tokenizer()
    _,dev,_ = prepare.load()
    _,prose,_ = corpus.load()
    original = pretrain.state(mx,old)
    def measure(model):
        planner.before_load()
        return train.validate(mx,nn,model,dev,prose,tok)
    baseline = measure(old)
    trials = []
    for percent in SHARES:
        w = percent/100
        combined.update(tree_map(lambda a,b:w*a+(1-w)*b,old.parameters(),tuned.parameters()))
        metrics = measure(combined)
        print(percent,{k:round(v["loss"],5) if isinstance(v,dict) else v
                       for k,v in metrics.items()},flush=True)
        trials.append(dict(percent=percent,dev=metrics))
    selected = select(baseline,trials)
    report = dict(previous=baseline,trials=trials,selected=selected,source=digest(Path(__file__)),
                  parent=digest(runtime.prior.PIN),checkpoint=digest(checkpoint))
    if selected:
        w = selected/100
        combined.update(tree_map(lambda a,b:w*a+(1-w)*b,old.parameters(),tuned.parameters()))
        report["sha256"] = pretrain.checkpoint(mx,combined,original,folder/runtime.WEIGHTS)
    return report


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    pin = runtime.verify()
    selected = pin["training"]["fit"]["selected"]
    checkpoint = train.DEST/f"epoch-{selected}.safetensors"
    if digest(checkpoint)!=pin["package"]["files"][runtime.WEIGHTS]:
        raise ValueError("Use the original supervised weights")
    planner = Planner("eco")
    with tempfile.TemporaryDirectory(dir=corpus.RUN) as tmp:
        folder = Path(tmp)/"experiment"
        folder.mkdir()
        with model_session("training",planner=planner):
            import mlx.core as mx
            import mlx.nn as nn
            mx.set_default_device(mx.gpu)
            result = run(mx,nn,planner,folder,checkpoint)
        if runtime.verify()!=pin:
            raise ValueError("Initial package changed")
        (folder/"meta.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
        folder.rename(DEST)
    print("Selected",result["selected"])


if __name__=="__main__":
    main()
