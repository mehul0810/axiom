"""Isolated prompt-only inference. Selectors see no expected outputs or grades."""
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals.nano26_worker import CAP, Planner, completion, model_session, nano
from model.nano26 import guarded, runtime as prior

BASE, OLD = "axiom-nano-2.6-guarded", "axiom-nano-2.6-lm"
KEY, STRICT, RAW = "axiom-nano-2.7", "axiom-nano-2.7-strict", "axiom-nano-2.7-lm"


def run(requests, mode):
    if mode not in ("controls", "candidate", "history") or any(
            set(r) != {"id", "prompt"} for r in requests):
        raise ValueError("Expected prompt-only requests")
    planner, tok = Planner("eco"), nano.Tokenizer()
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        parent = guarded.load()
        if mode == "controls":
            net, names = prior.load(raw=True), (BASE, OLD)
        else:
            from model.nano27 import runtime
            policy = runtime.load(parent=parent)
            if mode == "candidate":
                net, names = runtime.load(raw=True), (KEY, STRICT, RAW)
            else:
                names = ()
        arms = {k: dict(model=k, cases=[]) for k in names}
        history = []
        for i, item in enumerate(requests):
            if i % 32 == 0:
                planner.before_load()
            cap = 160 if mode == "history" and str(item["id"]).startswith("rephrased-") else CAP
            ids = nano.prompt_ids(tok, item["prompt"], cap)
            if mode != "controls":
                proposal = policy.propose(tok.decode(ids[2:-1]))
                if mode == "history" and proposal is None:
                    continue
            if planner(cap).check().max_tokens < cap:
                raise ValueError("Insufficient output budget")

            def row(output):
                return dict(id=item["id"], prompt_tokens=len(ids), **completion(*output))

            before = parent.generate(mx, tok, ids, cap)
            if mode == "history":
                history.append(dict(index=i, before=row(before)))
                continue
            raw = row((*nano.generate_counted(mx, net, tok, ids, cap), "language"))
            if mode == "controls":
                arms[BASE]["cases"].append(row(before))
                arms[OLD]["cases"].append(raw)
            else:
                for key in (KEY, STRICT):
                    reply = policy.apply(tok, before, proposal, cap, strict=key == STRICT)
                    arms[key]["cases"].append(row(reply))
                arms[RAW]["cases"].append(raw)
            if (i+1) % 100 == 0:
                print(mode, i+1, "of", len(requests), file=sys.stderr, flush=True)
        return history if mode == "history" else arms


if __name__ == "__main__":
    json.dump(run(json.load(sys.stdin), sys.argv[1]), sys.stdout)
