"""Collect first responses without giving the model labels or execution tests."""
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals import nano37_generate as previous
from evals.nano37_generate import Planner, model_session, worker, nano, PEERS

BASE, KEY = previous.KEY, "nano-3.8"
MODELS = (BASE, KEY, *PEERS)
RAW = ("nano-3.1", "nano-3.8-base")


def check(key, rows, cap):
    if key not in (*MODELS, *RAW) or type(cap) is not int or not isinstance(rows, list):
        raise ValueError("Invalid generation arm or packet")
    for row in rows:
        if not isinstance(row, dict) or ("choices" in row and
                (not isinstance(row["choices"], list) or
                 any(type(s) is not str or not s.strip() or len(s) > 4096 for s in row["choices"]))):
            raise ValueError("Invalid row or unlabeled options")
    previous.check(BASE, rows, cap)


def identity(key, pin):
    if key == RAW[1]:
        return dict(weights=pin["weights"], parent=pin["base"], encoder=False)
    return {k: pin[k] for k in ("weights", "parent")}


def run(key, rows, cap):
    check(key, rows, cap)
    if key in previous.MODELS:
        return previous.run(key, rows, cap)

    planner = Planner("eco")
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        if key == RAW[0]:
            from model.nano31 import runtime
        else:
            from model.nano38 import runtime
        pin = runtime.verify()
        net = runtime.load_base() if key == RAW[1] else runtime.load()
        tok = nano.Tokenizer()

        def forward(x):
            return net(x)[0]

        results = []
        for i, row in enumerate(rows, 1):
            if planner(cap).check().max_tokens < cap:
                raise ValueError("Insufficient generation budget")
            prompt = nano.prompt_ids(tok, row["prompt"], cap)
            answer, stop, count = nano.generate_counted(mx, net, tok, prompt, cap)
            out = dict(index=i, answer=answer, stopped=stop, generation_tokens=count, prompt_tokens=len(prompt))
            if "choices" in row:
                control = nano.prompt_ids(tok, row["control"], cap)
                for label, prefix in (("spaced", " "), ("original", "")):
                    tokens = [tok.encode(prefix + word) for word in row["choices"]]
                    scores, rank = worker.likelihood(mx, forward, prompt, tokens)
                    without, _ = worker.likelihood(mx, forward, control, tokens)
                    out[label] = dict(scores=scores, rank=rank, control=without, lengths=list(map(len, tokens)))
            results.append(out)
            if i % 80 == 0:
                print(key, i, "of", len(rows), file=sys.stderr, flush=True)
        if runtime.verify() != pin:
            raise ValueError("Changed checkpoint")
    return dict(model=key, identity=identity(key, pin), rows=results)


if __name__ == "__main__":
    json.dump(run(sys.argv[1], json.load(sys.stdin), int(sys.argv[2])), sys.stdout, allow_nan=False)
