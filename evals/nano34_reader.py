"""Greedy Nano reading, followed by separate four-way probes under each token boundary."""
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals import nano33_reader as prior

worker = prior.worker
BASE, KEY = prior.KEY, "nano-3.4"
FRESH, PREVIOUS, PROMPTS = 160, 568, 80


def check(key, rows):
    ranked = FRESH + (PREVIOUS if key == KEY else 0)
    if (key not in (KEY, BASE) or len(rows) != ranked + (PROMPTS if key == KEY else 0)
            or any(set(row) != {"prompt", "control", "choices"} or len(row["choices"]) != 4
                   or sorted(set(row["choices"])) != row["choices"] for row in rows[:ranked])
            or any(set(row) != {"prompt"} for row in rows[ranked:])):
        raise ValueError("Expected only unlabeled reading prompts for the requested model")


def run(key, rows):
    check(key, rows)
    if key == BASE:
        from model.nano33 import runtime
    else:
        from model.nano34 import runtime
    planner = worker.Planner("eco")
    with worker.model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        pin = runtime.verify()
        net = runtime.load()
        tok, cap = worker.nano.Tokenizer(), worker.CAP

        def forward(x):
            return net(x)[0]

        answers = []
        for i, row in enumerate(rows, 1):
            if planner(cap).check().max_tokens < cap:
                raise ValueError("Incomplete generation budget")
            prompt = worker.nano.prompt_ids(tok, row["prompt"], cap)
            answer, stopped, count = worker.nano.generate_counted(mx, net, tok, prompt, cap)
            out = dict(index=i, answer=answer, stopped=stopped, generation_tokens=count)
            if "choices" in row:
                control = worker.nano.prompt_ids(tok, row["control"], cap)
                for label, prefix in (("original", ""), ("spaced", " ")):
                    tokens = [tok.encode(prefix + word) for word in row["choices"]]
                    scores, ranks = worker.likelihood(mx, forward, prompt, tokens)
                    without, _ = worker.likelihood(mx, forward, control, tokens)
                    out[label] = dict(scores=scores, rank=ranks, control=without, lengths=list(map(len, tokens)))
            answers.append(out)
            if i % 40 == 0:
                print(key, i, "of", len(rows), file=sys.stderr, flush=True)
        if pin != runtime.verify():
            raise ValueError("Changed reading checkpoint")
        return dict(model=key, identity={k: pin[k] for k in ("weights", "parent")}, rows=answers)


if __name__ == "__main__":
    json.dump(run(sys.argv[1], json.load(sys.stdin)), sys.stdout, allow_nan=False)
