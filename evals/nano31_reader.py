"""Unlabeled reading worker for a single greedy response and two ranking conventions."""
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals import nano30_reader as prior, reading_worker as worker

BASE, KEY = prior.KEY, "nano-3.1"


def run(key, rows):
    if (key not in (KEY, BASE) or not rows or any(
            set(row) != {"prompt", "control", "choices"} or len(row["choices"]) != 4
            or sorted(set(row["choices"])) != row["choices"] for row in rows)):
        raise ValueError("Expected Nano reading inputs with four unlabeled alternatives")
    if key == BASE:
        return prior.run(key, rows)
    from model.nano31 import runtime
    planner = worker.Planner("eco")
    with worker.model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        pin = runtime.verify()
        net = runtime.load()
        nano, cap = worker.nano, worker.CAP
        tok = nano.Tokenizer()

        def forward(x):
            return net(x)[0]

        outputs = []
        for index, item in enumerate(rows, 1):
            if planner(cap).check().max_tokens < cap:
                raise ValueError("Incomplete generation budget")
            prompt = nano.prompt_ids(tok, item["prompt"], cap)
            control = nano.prompt_ids(tok, item["control"], cap)
            answer, stopped, count = nano.generate_counted(mx, net, tok, prompt, cap)
            out = dict(index=index, answer=answer, stopped=stopped, generation_tokens=count)
            for field, space in (("original", ""), ("spaced", " ")):
                tokens = [tok.encode(space + w) for w in item["choices"]]
                values, rank = worker.likelihood(mx, forward, prompt, tokens)
                without, _ = worker.likelihood(mx, forward, control, tokens)
                out[field] = dict(scores=values, rank=rank, control=without, lengths=list(map(len, tokens)))
            outputs.append(out)
            if index % 40 == 0:
                print(key, index, "of", len(rows), file=sys.stderr, flush=True)
        if runtime.verify() != pin:
            raise ValueError("Checkpoint changed during reading")
        return dict(model=key, identity={k: pin[k] for k in ("weights", "parent")}, rows=outputs)


if __name__ == "__main__":
    json.dump(run(sys.argv[1], json.load(sys.stdin)), sys.stdout, allow_nan=False)
