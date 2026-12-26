"""One answer per prompt and model. This worker receives no tests or correct answers."""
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
from model.nano19 import runtime as previous
from model.nano20 import runtime

BASE = "axiom-nano-2.0-lm"
KEY = "axiom-nano-2.0"


def checked():
    pin = runtime.verify()
    if (pin["worker"]!=digest(Path(__file__)) or pin["context"]!=public_worker.CONTEXT
            or pin["max_tokens"]!=public_worker.CAP or pin["mlx"]!=version("mlx")):
        raise ValueError("Changed worker or incompatible model")
    return pin


def completion(answer,stop,count,route):
    return dict(answer=answer,finish_reason="stop" if stop else "length",
                generation_tokens=count,route=route)


def run(prompts,mode):
    if mode not in ("both","retention"):
        raise ValueError("Unknown evaluation")
    pin = checked()
    planner = Planner("eco")
    tok = nano.Tokenizer()
    cap = pin["max_tokens"]
    rows = []
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = runtime.load()
        for i,prompt in enumerate(prompts):
            if set(prompt)!={"id","prompt"}:
                raise ValueError("Expected only a prompt")
            if i%32==0:
                planner.before_load()
            ids = nano.prompt_ids(tok,prompt["prompt"],cap)
            row = dict(id=prompt["id"],prompt_tokens=len(ids))
            text = tok.decode(ids[2:-1])
            if mode=="both" or net.decide(text)[0]!="fallback":
                if planner(cap).check().max_tokens<cap:
                    raise ValueError("Insufficient generation budget")
                row[KEY] = completion(*runtime.generate_counted(mx,net,tok,ids,cap))
                if mode=="both":
                    row[BASE] = completion(*runtime.generate_counted(mx,net,tok,ids,cap,raw=True))
                else:
                    row["previous"] = completion(*previous.generate_counted(mx,net.previous,tok,ids,cap))
            rows.append(row)
    if checked()!=pin:
        raise ValueError("Model changed while collecting")
    return dict(pin=pin,mode=mode,rows=rows)


if __name__=="__main__":
    json.dump(run(json.load(sys.stdin),sys.argv[1]),sys.stdout)
