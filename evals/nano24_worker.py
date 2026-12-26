"""Execute a single prompt-only adapter decision or unassisted generation."""
import json
from pathlib import Path
import sys

if __name__=="__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root),str(root/"src")]

from axiom_resources import Planner, model_session
from evals.nano21_worker import completion
from evals.public_worker import CAP
from model.nano import __main__ as nano
from model.nano24 import runtime

KEY, RAW = "axiom-nano-2.4","axiom-nano-2.4-lm"


def run(requests,raw):
    planner,tok = Planner("eco"),nano.Tokenizer()
    rows = []
    proposals = []
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = runtime.load(raw=raw)
        for i,r in enumerate(requests):
            if set(r)!={"id","prompt"}:
                raise ValueError("Only IDs and prompts may enter generation")
            if i%32==0:
                planner.before_load()
            ids = nano.prompt_ids(tok,r["prompt"],CAP)
            row = dict(id=r["id"],prompt_tokens=len(ids))
            if raw:
                if planner(CAP).check().max_tokens<CAP:
                    raise ValueError("Insufficient token budget")
                row.update(completion(*runtime.generate_counted(mx,net,tok,ids,CAP,raw=True)))
            else:
                text = tok.decode(ids[2:-1])
                route,answer = net.propose(text)
                # Diagnostic only. This must never replace a deferred answer.
                proposal = net.suggest(text,ids) if runtime.eligible(text) and len(ids)<=384 else None
                if route=="span" and proposal!=answer:
                    raise ValueError("Unstable reader")
                proposals.append(proposal)
                row["route"] = route
                if (route,answer)!=runtime.INHERIT:
                    if route!="span" or answer not in text or planner(CAP).check().max_tokens<CAP:
                        raise ValueError("Unsupported action")
                    row.update(completion(*runtime.previous.completion(tok,answer,route,CAP)))
            rows.append(row)
    return dict(model=RAW if raw else KEY,cases=rows,proposals=proposals)


if __name__=="__main__":
    if sys.argv[1:] not in (["raw"],["integrated"]):
        raise SystemExit("Choose raw or integrated")
    json.dump(run(json.load(sys.stdin),sys.argv[1]=="raw"),sys.stdout)
