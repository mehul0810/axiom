"""Greedy controlled replay. The model receives token IDs only."""
import json
from pathlib import Path
import sys
from time import perf_counter

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals.nano30_replay_worker import CAP, Planner, completion, model_session, nano

KEY = "nano-3.1"


def identity(runtime):
    pin = runtime.verify()
    return {k: pin[k] for k in ("weights", "parent")}


def collect(runtime, rows, key):
    """Share the full-token decoder protocol across checkpoints with verify/load APIs."""
    if not rows or any(set(r) != {"id", "prompt"} for r in rows):
        raise ValueError("Expected prompt-only replay requests")
    tok, planner = nano.Tokenizer(), Planner("eco")
    pin = identity(runtime)
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        mx.reset_peak_memory()
        net = runtime.load()
        mx.synchronize()
        start = perf_counter()
        answers = []
        for i, row in enumerate(rows, 1):
            if planner(CAP).check().max_tokens < CAP:
                raise ValueError("Insufficient generation budget")
            ids = nano.prompt_ids(tok, row["prompt"], CAP)
            answer = completion(*nano.generate_counted(mx, net, tok, ids, CAP), "language")
            answers.append(dict(id=row["id"], prompt_tokens=len(ids), **answer))
            if i % 100 == 0:
                print(key, i, "of", len(rows), file=sys.stderr, flush=True)
        mx.synchronize()
        metrics = dict(generation_seconds=perf_counter() - start, peak_mlx_bytes=mx.get_peak_memory(),
                       tokens_including_stops=sum(r["generation_tokens"] for r in answers))
    if pin != identity(runtime):
        raise ValueError("Changed checkpoint during generation")
    return dict(model=key, identity=pin, cases=answers, metrics=metrics)


if __name__ == "__main__":
    if sys.argv[1:] != [KEY]:
        raise ValueError("Expected Nano 3.1")
    from model.nano31 import runtime
    json.dump(collect(runtime, json.load(sys.stdin), KEY), sys.stdout, allow_nan=False)
