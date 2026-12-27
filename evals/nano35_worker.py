"""Run the 3.5 decoder on unlabeled inputs, with no grading data in the worker."""
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals import nano31_replay_worker as generator, nano34_recovery_worker as actions
from evals.nano31_replay_worker import Planner, collect, identity, model_session, nano
from evals.nano33_tasks import CAP, PACKETS, files

KEY = "nano-3.5"


def sources(*paths):
    from model.nano35 import prepare, runtime
    return files([Path(__file__), Path(generator.__file__), Path(actions.__file__), Path(nano.__file__),
                  Path(runtime.__file__), runtime.PIN, prepare.PIN, prepare.PLAN, *paths])


def decoder(key):
    if key == KEY:
        from model.nano35 import runtime
    elif key == "nano-3.4":
        from model.nano34 import runtime
    else:
        raise ValueError("Unknown exercise model")
    return runtime


def model(key=KEY):
    return identity(decoder(key))


def run_prompts(prompts, key=KEY):
    valid_sizes = (48, 96, 192) if key == KEY else (48,)
    if (not isinstance(prompts, list) or len(prompts) not in valid_sizes
            or any(type(q) is not str or not q.strip() or len(q) > 4096 for q in prompts)):
        raise ValueError("Expected unlabeled exercise prompts")
    runtime = decoder(key)
    planner = Planner("eco")
    pin = identity(runtime)
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        net, tok = runtime.load(), nano.Tokenizer()
        rows = []
        for i, prompt in enumerate(prompts):
            if planner(CAP).check().max_tokens < CAP:
                raise ValueError("Insufficient output budget")
            ids = nano.prompt_ids(tok, prompt, CAP)
            text, stopped, n = nano.generate_counted(mx, net, tok, ids, CAP)
            rows.append(dict(index=i % 48, answer=text, stopped=stopped, generation_tokens=n,
                             prompt_tokens=len(ids)))
    if identity(runtime) != pin:
        raise ValueError("Changed exercise decoder")
    return dict(key=key, info=dict(pin, format="roles"), rows=rows)


def exercises(prompts):
    if not isinstance(prompts, list) or len(prompts) != len(PACKETS) * 48:
        raise ValueError("Expected 192 unlabeled prompts")
    return run_prompts(prompts)


if __name__ == "__main__":
    if sys.argv[1:] == ["--exercises", KEY]:
        result = exercises(json.load(sys.stdin))
    elif sys.argv[1:] == [KEY]:
        from model.nano35 import runtime
        result = collect(runtime, json.load(sys.stdin), KEY)
    else:
        raise ValueError("Expected Nano 3.5")
    json.dump(result, sys.stdout, allow_nan=False)
