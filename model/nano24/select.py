"""Choose update size on development examples before any test generation."""
import json
import math
from pathlib import Path
import tempfile

from axiom_resources import Planner,model_session
from evals.nano12_controls import save
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest
from model.nano18.train import validation
from model.nano21 import runtime as base
from . import prepare, train

PIN = prepare.HERE/"selection.json"
SELECTED = prepare.RUN/"selected"
SCALES = (0.25,0.50,0.75,1.0)


def choose(before,trials):
    # Prefer complete correct answers among candidates with a loss improvement.
    # Fallback to the original fit only as an isolated research result.
    def correct(row):
        return sum(row["exact"].values())
    if len(trials)!=len(SCALES) or not all(math.isfinite(r["loss"]) for r in trials):
        raise ValueError("Incomplete or non-finite development comparison")
    eligible = [i for i,r in enumerate(trials)
                if r["loss"]<before["loss"] and correct(r)>correct(before)]
    if not eligible:
        return len(SCALES)-1
    return max(eligible,key=lambda i:(correct(trials[i]),-trials[i]["loss"],-i))


def identity():
    return dict(source=digest(Path(__file__)),fit=digest(train.PIN),scales=list(SCALES))


def verify():
    fit = train.verify()
    result = json.loads(PIN.read_text())
    if (result["identity"]!=identity() or result["dev"][-1]!=fit["after"]
            or result["scale"]!=SCALES[choose(fit["before"],result["dev"])]
            or result["weights"]!=digest(SELECTED/train.WEIGHTS)):
        raise ValueError("Changed development selection")
    return result


def main():
    if PIN.exists() or SELECTED.exists():
        raise FileExistsError("Selection already made")
    fit = train.verify()
    original = identity()
    pool,_ = prepare.read()
    dev = [(kind,q,a) for kind,_,q,a,_,_ in pool["dev"]]
    planner,tok = Planner("eco"),Tokenizer()
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as tmp:
        folder = Path(tmp)/"selected"
        folder.mkdir()
        with model_session("training",planner=planner):
            import mlx.core as mx
            import mlx.nn as nn
            from model.nano.model import Decoder
            mx.set_default_device(mx.gpu)
            start = mx.load(str(base.EXPORT/base.WEIGHTS))
            end = mx.load(str(train.FIT/train.WEIGHTS))
            if start.keys()!=end.keys() or len(start)!=80:
                raise ValueError("Different model layouts")

            def build(alpha):
                model = Decoder("fp16")
                model.load_weights([(k,a+(end[k]-a)*alpha if alpha!=1 else end[k])
                                    for k,a in start.items()],strict=True)
                mx.eval(model.parameters())
                return model

            trials = []
            for scale in SCALES:
                planner.before_load()
                result = validation(mx,nn,build(scale),dev,tok)
                trials.append(result)
                print(scale,result,flush=True)
            if trials[-1]!=fit["after"]:
                raise ValueError("Unable to reproduce full update")
            scale = SCALES[choose(fit["before"],trials)]
            selected = build(scale)
            from mlx.utils import tree_flatten
            for key,w in tree_flatten(selected.parameters()):
                if not mx.isfinite(w).all().item() or mx.array_equal(w,start[key]).item():
                    raise ValueError("Invalid update "+key)
            selected.save_weights(str(folder/train.WEIGHTS))
        if original!=identity() or train.verify()!=fit:
            raise ValueError("Training inputs changed during selection")
        sha = digest(folder/train.WEIGHTS)
        folder.rename(SELECTED)
    save(PIN,dict(identity=original,dev=trials,scale=scale,weights=sha))
    print("Chosen update size",verify()["scale"])


if __name__=="__main__":
    main()
