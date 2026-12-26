"""First-answer inference. Input contains only identifiers and requests."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT),str(ROOT/"src")]

from axiom_resources import Planner, model_session
from evals.nano21_worker import completion
from evals.public_worker import CAP
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano21 import runtime
from model.nano22 import balanced_runtime as trial

KEY = "axiom-nano-2.2"
RAW = KEY + "-lm"
REPEAT = "repeat"


def run(prompts):
    stamp = digest(trial.PIN)
    planner = Planner("eco")
    tok = nano.Tokenizer()
    results = {k: [] for k in (KEY, RAW, REPEAT)}
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        net = trial.load()
        repeat = trial.load(raw=True, arm="repeat")
        for i, row in enumerate(prompts):
            if set(row) != {"id","prompt"} or planner(CAP).check().max_tokens < CAP:
                raise ValueError("Wrong input or insufficient generation budget")
            ids = nano.prompt_ids(tok, row["prompt"], CAP)
            for key, model in ((RAW, net), (REPEAT, repeat), (KEY, net)):
                answer = completion(*runtime.generate_counted(mx, model, tok, ids, CAP, raw=key != KEY))
                if key == KEY and answer["route"] == "program":
                    if runtime.Decoder.decide(net, tok.decode(ids[2:-1]))[0] == "header":
                        answer["route"] = "phrases"
                results[key].append(dict(id=row["id"], prompt_tokens=len(ids), **answer))
            if (i+1) % 50 == 0:
                print(i+1, "of", len(prompts), file=sys.stderr, flush=True)
    if digest(trial.PIN) != stamp:
        raise ValueError("Fit changed during collection")
    return dict(fits=stamp, runs=results)


if __name__ == "__main__":
    json.dump(run(json.load(sys.stdin)), sys.stdout)
