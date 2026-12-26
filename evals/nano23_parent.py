"""Prompt-only baseline worker for the preserved 2.2 preview."""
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
from model.nano21 import runtime
from model.nano22 import preserved


def run(requests):
    tok, planner = nano.Tokenizer(), Planner("eco")
    rows = []
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = preserved.load()
        for item in requests:
            if set(item) != {"prompt","id"} or planner(CAP).check().max_tokens < CAP:
                raise ValueError("Expected prompt only at full budget")
            ids = nano.prompt_ids(tok, item["prompt"], CAP)
            answer = completion(*runtime.generate_counted(mx, net, tok, ids, CAP))
            rows.append(dict(id=item["id"], prompt_tokens=len(ids), **answer))
    return dict(model="axiom-nano-2.2", cases=rows)


if __name__ == "__main__":
    json.dump(run(json.load(sys.stdin)), sys.stdout)
