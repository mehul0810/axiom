"""Run one Nano 3.4 checkpoint on unlabeled replay or exercise inputs."""
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals.nano31_replay_worker import collect, identity, model_session, nano, Planner
from evals.nano33_tasks import CAP, PACKETS

KEY = "nano-3.4"


def candidate_id():
    from model.nano34 import runtime
    return dict(identity(runtime), format="roles")


def generate(key, prompts):
    """Use one decoder with a new cache for each of the four 48-example comparisons."""
    if (key != KEY or not isinstance(prompts, list) or len(prompts) != 48 * len(PACKETS)
            or any(type(q) is not str or not q.strip() or len(q) > 4096 for q in prompts)):
        raise ValueError("Expected Nano 3.4 and 192 unlabeled prompts")
    from model.nano34 import runtime
    planner = Planner("eco")
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        info = candidate_id()
        tok, net = nano.Tokenizer(), runtime.load()
        rows = []
        for index, prompt in enumerate(prompts):
            if planner(CAP).check().max_tokens < CAP:
                raise ValueError("Insufficient generation budget")
            ids = nano.prompt_ids(tok, prompt, CAP)
            answer, stop, count = nano.generate_counted(mx, net, tok, ids, CAP)
            rows.append(dict(index=index % 48, prompt_tokens=len(ids), generation_tokens=count,
                             answer=answer, stopped=stop))
        if candidate_id() != info:
            raise ValueError("Changed exercise decoder")
        return dict(key=key, info=info, rows=rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["--exercises", KEY]:
        result = generate(KEY, json.load(sys.stdin))
    elif sys.argv[1:] == [KEY]:
        from model.nano34 import runtime
        result = collect(runtime, json.load(sys.stdin), KEY)
    else:
        raise ValueError("Expected Nano 3.4")
    json.dump(result, sys.stdout, allow_nan=False)
