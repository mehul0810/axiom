"""Greedy first answers. The subprocess receives prompt text and opaque IDs only."""
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from axiom_resources import Planner, model_session
from evals.nano21_worker import completion
from evals.public_worker import CAP
from model.nano import __main__ as nano
from model.nano21 import apple, runtime as retained
from model.nano25 import runtime as prior

BASE, OLD = "axiom-nano-2.5", "axiom-nano-2.5-lm"
PARENT, RAW, KEY = "axiom-nano-2.3-lm", "axiom-nano-2.6-lm", "axiom-nano-2.6"


def run(requests, mode):
    if mode not in ("controls", "candidate", "history"):
        raise ValueError("Unknown worker")
    planner, tok = Planner("eco"), nano.Tokenizer()
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        planner.before_load()
        policy = prior.load()
        if mode == "controls":
            nets = {BASE: policy, OLD: prior.load(raw=True),
                    PARENT: apple.language(retained.EXPORT / retained.WEIGHTS,
                                           retained.verify(raw=True)["weights"])}
        else:
            from model.nano26 import runtime
            new = runtime.load(parent=policy)
            nets = {} if mode == "history" else {KEY: new, RAW: runtime.load(raw=True)}
        arms = {k: dict(model=k, cases=[]) for k in nets}
        changes = []
        for i, item in enumerate(requests):
            if set(item) != {"id", "prompt"}:
                raise ValueError("Unexpected fields in inference")
            if i % 32 == 0:
                planner.before_load()
            cap = 160 if mode == "history" and str(item["id"]).startswith("rephrased-") else CAP
            if planner(cap).check().max_tokens < cap:
                raise ValueError("Insufficient output budget")
            ids = nano.prompt_ids(tok, item["prompt"], cap)
            def row(reply):
                return dict(id=item["id"], prompt_tokens=len(ids), **completion(*reply))
            if mode == "history":
                decision = new.propose(tok.decode(ids[2:-1]))
                if decision is None:
                    continue
                before = policy.generate(mx, tok, ids, cap)
                after = new.apply(tok, before, decision, cap)
                if after != before:
                    changes.append(dict(index=i, before=row(before), after=row(after)))
            else:
                for key, net in nets.items():
                    reply = (net.generate(mx, tok, ids, cap) if key in (BASE, KEY)
                             else (*nano.generate_counted(mx, net, tok, ids, cap), "language"))
                    arms[key]["cases"].append(row(reply))
            if (i + 1) % 100 == 0:
                print(mode, i + 1, "of", len(requests), file=sys.stderr, flush=True)
        return changes if mode == "history" else arms


if __name__ == "__main__":
    json.dump(run(json.load(sys.stdin), sys.argv[1]), sys.stdout)
