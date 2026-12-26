"""Standalone generation from frozen pilot weights. Receive only IDs and prompts."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__=="__main__":
    sys.path[:0] = [str(ROOT),str(ROOT/"src")]

from axiom_resources import Planner, model_session
from evals.public_worker import CAP
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano21 import apple, runtime

FITS = ROOT/"model/nano22/fits.json"


def run(arm,prompts):
    pin = json.loads(FITS.read_text())
    if arm=="axiom-nano-2.1-lm":
        path = runtime.EXPORT
        sha = pin["identity"]["parent"]
    elif arm in ("repeat","diverse"):
        path = nano.BASE/"experiment22"/arm
        sha = pin["arms"][arm]["sha256"]
    else:
        raise ValueError("Unknown pilot")
    planner = Planner("eco")
    tok = nano.Tokenizer()
    rows = []
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        model = apple.language(path/runtime.WEIGHTS,sha)
        for i,q in enumerate(prompts):
            if set(q)!={"id","prompt"} or planner(CAP).check().max_tokens<CAP:
                raise ValueError("Expected prompt-only first-answer evaluation")
            ids = nano.prompt_ids(tok,q["prompt"],CAP)
            answer,stop,n = nano.generate_counted(mx,model,tok,ids,CAP)
            rows.append(dict(id=q["id"],answer=answer,finish_reason="stop" if stop else "length",
                             prompt_tokens=len(ids),generation_tokens=n))
            if (i+1)%100==0:
                print(arm,i+1,"of",len(prompts),file=sys.stderr,flush=True)
    if digest(path/runtime.WEIGHTS)!=sha or json.loads(FITS.read_text())!=pin:
        raise ValueError("Checkpoint changed during inference")
    return dict(model=arm,weights=sha,cases=rows)


if __name__=="__main__":
    json.dump(run(sys.argv[1],json.load(sys.stdin)),sys.stdout)
