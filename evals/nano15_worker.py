"""Raw Nano 1.5 inference in an isolated interpreter, with no answers or graders."""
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
from model.nano15 import runtime,train

KEY = "axiom-nano-1.5"
PIN = runtime.HERE/"candidate.json"


def identity():
    meta = runtime.verify()
    if (public_worker.CAP!=384 or public_worker.CONTEXT!=2048
            or meta["spec"]!=train.signature() or meta["step"]!=train.TOTAL
            or len(meta["validation"])!=len(train.CHECKS)):
        raise ValueError("Wrong training run")
    return dict(weights=meta["sha256"],params=meta["params"],spec=meta["spec"],
                context=public_worker.CONTEXT,max_tokens=public_worker.CAP,
                worker=digest(Path(__file__)),step=meta["step"])


def checked():
    pin = json.loads(PIN.read_text())
    if identity()!=pin:
        raise ValueError("Candidate identity changed")
    return pin


def run(prompts):
    import mlx.core as mx
    pin = checked()
    planner = Planner("eco")
    cap = public_worker.CAP
    tok = nano.Tokenizer()
    rows = []
    with model_session("benchmark",planner=planner):
        mx.set_default_device(mx.gpu)
        model = runtime.load(runtime.EXPORT,runtime.verify())
        verified = runtime.verify_parent(model)
        if verified!=runtime.PARENT_TENSORS or checked()!=pin:
            raise ValueError("Frozen 1.3 tensors or candidate identity changed")
        for row in prompts:
            if set(row)!={"id","prompt"} or planner(cap).check().max_tokens<cap:
                raise ValueError("Unexpected input or insufficient decoding budget")
            tick = time.perf_counter()
            ids = nano.prompt_ids(tok,row["prompt"],cap)
            answer,stop,count = generate_counted(mx,model,tok,ids,cap)
            rows.append(dict(id=row["id"],answer=answer,finish_reason="stop" if stop else "length",
                             prompt_tokens=len(ids),generation_tokens=count,seconds=time.perf_counter()-tick))
    return dict(model=KEY,cases=rows,mlx=pin["spec"]["mlx"],provenance=pin,parent_tensors=verified)


if __name__=="__main__":
    json.dump(run(json.load(sys.stdin)),sys.stdout)
