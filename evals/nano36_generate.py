"""Greedy offline inference. This worker accepts no labels, tests or reference solutions."""
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals import reading_worker as worker
from evals.reading_worker import nano, PEERS, model_session, Planner

BASE, KEY = "nano-3.5", "nano-3.6"
MODELS = (BASE, KEY, *PEERS)


def check(key, rows, cap):
    if key not in MODELS or cap not in (32, 96) or not 1 <= len(rows) <= 1200:
        raise ValueError("Invalid generation budget or checkpoint")
    for row in rows:
        if (set(row) not in ({"prompt"}, {"prompt","control","choices"})
                or any(type(s) != str or not s.strip() or len(s) > 4096
                       for s in (row["prompt"], row.get("control","-")))):
            raise ValueError("Expected unlabeled prompt")
        if "choices" in row:
            words = row["choices"]
            if cap != 32 or len(words) != 4 or sorted(set(words)) != words:
                raise ValueError("Expected four distinct ordered choices")


def run(key, rows, cap):
    check(key, rows, cap)
    planner = Planner("eco")
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        if key in PEERS:
            from evals import reading_peers
            forward, encode, option, generate, info = reading_peers.load(key, mx, cap)
        else:
            if key == BASE:
                from model.nano35 import runtime
            else:
                from model.nano36 import runtime
            pin = runtime.verify()
            info = {k:pin[k] for k in ("weights","parent")}
            net, tok = runtime.load(), nano.Tokenizer()
            forward = lambda x: net(x)[0]
            encode = lambda q: nano.prompt_ids(tok, q, cap)

        results = []
        for i, row in enumerate(rows, 1):
            if planner(cap).check().max_tokens < cap:
                raise ValueError("Insufficient generation budget")
            prompt = encode(row["prompt"])
            out = dict(index=i)
            if key in PEERS:
                out["answer"] = generate(row["prompt"])
            else:
                answer, stop, count = nano.generate_counted(mx, net, tok, prompt, cap)
                out.update(answer=answer, stopped=stop, generation_tokens=count, prompt_tokens=len(prompt))
            if "choices" in row:
                control = encode(row["control"])
                for label in (("spaced",) if key in PEERS else ("spaced","original")):
                    if key in PEERS:
                        tokens = list(map(option, row["choices"]))
                    else:
                        prefix = " " if label == "spaced" else ""
                        tokens = [tok.encode(prefix+w) for w in row["choices"]]
                    scores, rank = worker.likelihood(mx, forward, prompt, tokens)
                    without, _ = worker.likelihood(mx, forward, control, tokens)
                    out[label] = dict(scores=scores, rank=rank, control=without, lengths=list(map(len,tokens)))
            results.append(out)
            if i % 80 == 0:
                print(key, i, "of", len(rows), file=sys.stderr, flush=True)
        if key not in PEERS and runtime.verify() != pin:
            raise ValueError("Changed checkpoint")
    return dict(model=key, identity=info, rows=results)


if __name__ == "__main__":
    json.dump(run(sys.argv[1], json.load(sys.stdin), int(sys.argv[2])), sys.stdout, allow_nan=False)
