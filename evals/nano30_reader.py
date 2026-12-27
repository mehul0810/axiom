"""Score both answer boundary conventions on the identical token prefix."""
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/"src")]

from evals import reading_worker as worker

BASE, KEY = worker.KEY, "nano-3.0"


def run(key, rows):
    if (key not in (BASE, KEY) or not rows
            or any(set(r) != {"prompt", "control", "choices"} or len(r["choices"]) != 4
                   or sorted(set(r["choices"])) != r["choices"] for r in rows)):
        raise ValueError("Expected prompts and four unlabeled alternatives")
    planner = worker.Planner("eco")
    with worker.model_session("benchmark", planner=planner):
        import mlx.core as mx
        from model.nano30 import runtime
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        source = runtime if key == KEY else worker.separate
        pin = runtime.verify() if key == KEY else source.runtime.verify()
        info = dict(parent=pin["parent"], weights=pin["weights"])
        net = source.load()
        nano, limit = worker.nano, worker.CAP
        tok = nano.Tokenizer()

        def forward(x):
            return net(x)[0]

        results = []
        for i, item in enumerate(rows, 1):
            if planner(limit).check().max_tokens < limit:
                raise ValueError("Incomplete generation budget")
            prefix = nano.prompt_ids(tok, item["prompt"], limit)
            control = nano.prompt_ids(tok, item["control"], limit)
            answer = nano.generate(mx, net, tok, prefix, limit)[0]
            row = dict(index=i, answer=answer)
            for name, sep in (("original", ""), ("spaced", " ")):
                tokens = [tok.encode(sep+w) for w in item["choices"]]
                score, rank = worker.likelihood(mx, forward, prefix, tokens)
                without, _ = worker.likelihood(mx, forward, control, tokens)
                row[name] = dict(scores=score, rank=rank, control=without, lengths=list(map(len,tokens)))
            results.append(row)
            if i%40 == 0:
                print(key, i, "of", len(rows), file=sys.stderr, flush=True)
        return dict(model=key, identity=info, rows=results)


if __name__ == "__main__":
    json.dump(run(sys.argv[1], json.load(sys.stdin)), sys.stdout, allow_nan=False)
