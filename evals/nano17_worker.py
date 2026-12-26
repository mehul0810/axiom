"""Score both frozen practice policies with the same prompts and no keys."""
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if __name__=="__main__":
    sys.path[:0] = [str(ROOT),str(ROOT/"src")]

from axiom_resources import Planner,model_session
from evals import public_worker
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano12.runtime import generate_counted
from model.nano17 import runtime

KEYS = ("axiom-nano-1.7-fixed","axiom-nano-1.7-rsi")


def checked():
    pin = runtime.verify()
    if (pin["worker"]!=digest(Path(__file__)) or pin["selected"] not in runtime.MODES
            or pin["context"]!=public_worker.CONTEXT or pin["max_tokens"]!=public_worker.CAP
            or pin["mlx"]!=version("mlx")):
        raise ValueError("Unexpected worker or candidate")
    return pin


def run(prompts):
    pin = checked()
    planner = Planner("eco")
    tok = nano.Tokenizer()
    cap = pin["max_tokens"]
    models = [dict(model=k,mode=m,mlx=pin["mlx"],provenance=pin,cases=[])
              for k,m in zip(KEYS,("fixed","adaptive"),strict=True)]
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = runtime.load()
        for row in prompts:
            if set(row)!={"id","prompt"} or planner(cap).check().max_tokens<cap:
                raise ValueError("Invalid prompt or insufficient budget")
            ids = nano.prompt_ids(tok,row["prompt"],cap)
            text = tok.decode(ids[2:-1])
            fallback = None
            for arm in models:
                start = time.perf_counter()
                proposed = net.actions.propose(text,arm["mode"])
                # Both variants have the exact same frozen fallback. Decode
                # it at most once and never choose between model answers.
                if proposed is None:
                    if fallback is None:
                        fallback = generate_counted(mx,net.parent,tok,ids,cap)
                    answer,stop,count = fallback
                else:
                    output = tok.encode(proposed)
                    answer,stop,count = tok.decode(output[:cap]),len(output)<cap,min(cap,len(output)+1)
                arm["cases"].append(dict(id=row["id"],answer=answer,action=proposed is not None,
                    finish_reason="stop" if stop else "length",prompt_tokens=len(ids),
                    generation_tokens=count,seconds=time.perf_counter()-start))
    if checked()!=pin:
        raise ValueError("Worker changed during evaluation")
    return models


if __name__=="__main__":
    json.dump(run(json.load(sys.stdin)),sys.stdout)
