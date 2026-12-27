"""Greedy Nano 3.0 generation with no answer keys, task metadata or auxiliary solvers."""
import json
from pathlib import Path
import sys
from time import perf_counter

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals.nano29_worker import CAP, Planner, completion, model_session, nano

KEY = "nano-3.0"


def identity():
    from model.nano30 import runtime
    pin = runtime.verify()
    return {k: pin[k] for k in ("weights", "parent")}


def run(rows, key):
    if key != KEY or not rows or any(set(r) != {"id", "prompt"} for r in rows):
        raise ValueError("Expected prompt-only Nano 3.0 requests")
    from model.nano30 import runtime
    tok, planner = nano.Tokenizer(), Planner("eco")
    pin = identity()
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
    if pin != identity():
        raise ValueError("Changed checkpoint during generation")
    return dict(model=key, identity=pin, cases=answers, metrics=metrics)


if __name__ == "__main__":
    json.dump(run(json.load(sys.stdin), sys.argv[1]), sys.stdout, allow_nan=False)
