"""Collect ungraded generator and integrated answers from prompts alone."""
from importlib.metadata import version
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__=="__main__":
    sys.path[:0] = [str(ROOT),str(ROOT/"src")]

from axiom_resources import Planner,model_session
from evals import public_worker
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano18 import runtime

KEYS = ("axiom-nano-1.8-lm","axiom-nano-1.8")


def checked():
    pin = runtime.verify()
    if (pin["worker"]!=digest(Path(__file__))
            or pin["context"]!=public_worker.CONTEXT or pin["max_tokens"]!=public_worker.CAP
            or pin["mlx"]!=version("mlx")):
        raise ValueError("Unexpected worker or candidate")
    return pin


def run(prompts,*,changes=False):
    pin = checked()
    planner = Planner("eco")
    tok = nano.Tokenizer()
    cap = pin["max_tokens"]
    arms = [dict(model=k,mode=m,mlx=pin["mlx"],provenance=pin,cases=[])
            for k,m in zip(KEYS,("language","integrated"),strict=True)]
    if changes:
        arms = arms[-1:]
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = runtime.load()
        for row in prompts:
            if set(row)!={"id","prompt"} or planner(cap).check().max_tokens<cap:
                raise ValueError("Wrong prompt format or insufficient budget")
            ids = nano.prompt_ids(tok,row["prompt"],cap)
            for arm in arms:
                result = runtime.generate_counted(mx,net,tok,ids,cap,
                          raw=arm["mode"]=="language",changes=changes)
                item = dict(id=row["id"],prompt_tokens=len(ids),route="parent")
                if result is not None:
                    answer,stop,count,route = result
                    item.update(answer=answer,finish_reason="stop" if stop else "length",
                                generation_tokens=count,route=route)
                arm["cases"].append(item)
    if checked()!=pin:
        raise ValueError("Worker changed during evaluation")
    return arms


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--changes"]):
        raise SystemExit("Expected prompts on stdin and optional --changes.")
    json.dump(run(json.load(sys.stdin),changes=len(sys.argv)>1),sys.stdout)
