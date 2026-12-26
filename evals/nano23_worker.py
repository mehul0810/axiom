"""Prompt-only 2.3 inference. A deferral reuses the exact preserved 2.2 response."""
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/"src")]

from axiom_resources import Planner, model_session
from evals.nano21_worker import completion
from evals.public_worker import CAP
from model.nano import __main__ as nano
from model.nano11.sources import digest

KEY = "axiom-nano-2.3"
ROUTES = ("program", "reading", "writing", "transform")


def run(requests):
    from model.nano23 import runtime
    if any(set(item) != {"id", "prompt"} for item in requests):
        raise ValueError("Only IDs and prompts may enter inference")
    stamp = digest(runtime.PIN)
    tok, planner = nano.Tokenizer(), Planner("eco")
    rows = []
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = runtime.load()
        for i, item in enumerate(requests):
            if i % 32 == 0:
                planner.before_load()
            ids = nano.prompt_ids(tok, item["prompt"], CAP)
            route, answer = net.propose(tok.decode(ids[2:-1]))
            row = dict(id=item["id"], prompt_tokens=len(ids), route=route)
            if (route, answer) != ("inherit", None):
                if route not in ROUTES or not isinstance(answer, str) or planner(CAP).check().max_tokens < CAP:
                    raise ValueError("Unexpected route or insufficient generation budget")
                row.update(completion(*runtime.completion(tok, answer, route, CAP)))
            rows.append(row)
    if digest(runtime.PIN) != stamp:
        raise ValueError("Fit changed during collection")
    return dict(model=KEY, cases=rows)


if __name__ == "__main__":
    json.dump(run(json.load(sys.stdin)), sys.stdout)
