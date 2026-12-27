"""Isolate the recovery checkpoint, its first responses and its evidence from the first trial."""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from evals import nano31_replay_worker as generator
from evals.nano31_replay_worker import Planner, collect, identity, model_session, nano
from evals.nano33_tasks import CAP, PACKETS
from evals.nano33_tasks import digest, files, save

KEY = "nano-3.4r"


def sources(*paths):
    from model.nano34 import prepare, recovery
    return files([Path(__file__), Path(generator.__file__), Path(nano.__file__),
                  Path(recovery.__file__), recovery.PIN, recovery.PLAN, prepare.PIN, prepare.PLAN, *paths])


def model():
    from model.nano34 import recovery
    return identity(recovery)


def generate(prompts):
    if not isinstance(prompts, list) or len(prompts) != 48 * len(PACKETS):
        raise ValueError("Expected 192 unlabeled exercises")
    return run_prompts(prompts)


def run_prompts(prompts):
    """Share identical generation with the 96-item development exercise."""
    if (not isinstance(prompts, list) or len(prompts) not in (96, 192)
            or any(type(q) is not str or not q.strip() or len(q) > 4096 for q in prompts)):
        raise ValueError("Expected only unlabeled prompts")
    from model.nano34 import recovery
    planner = Planner("eco")
    pin = model()
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        net, tok = recovery.load(), nano.Tokenizer()
        rows = []
        for i, prompt in enumerate(prompts):
            if planner(CAP).check().max_tokens < CAP:
                raise ValueError("Incomplete exercise budget")
            ids = nano.prompt_ids(tok, prompt, CAP)
            answer, stop, count = nano.generate_counted(mx, net, tok, ids, CAP)
            rows.append(dict(index=i % 48, answer=answer, stopped=stop, prompt_tokens=len(ids),
                             generation_tokens=count))
    if model() != pin:
        raise ValueError("Changed recovery decoder")
    return dict(key=KEY, info=dict(pin, format="roles"), rows=rows)


def start(run, pin, collect):
    if collect:
        if pin.exists():
            raise FileExistsError(pin)
        run.mkdir(mode=0o700, parents=True, exist_ok=True)


def finish(path, record, grade):
    if grade:
        save(path, record)
    if json.loads(path.read_text()) != record:
        raise ValueError("Inconsistent recovery recount")
    return record


def cli(description, pin, read, assess):
    parser = argparse.ArgumentParser(description=description)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--collect", action="store_true")
    action.add_argument("--grade", action="store_true")
    args = parser.parse_args()
    if args.collect:
        read(True)
        print("Sealed", KEY, digest(pin))
    else:
        result = assess(args.grade)
        print("Set total", result["baseline"], KEY, "gains losses")
        for name, row in result["scores"].items():
            if "counts" in row:
                print(name, row["total"], row["counts"][result["baseline"]], row["counts"][KEY],
                      row["raw"]["gains"], row["raw"]["losses"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--exercises", KEY]:
        result = generate(json.load(sys.stdin))
    elif sys.argv[1:] == [KEY]:
        from model.nano34 import recovery
        result = collect(recovery, json.load(sys.stdin), KEY)
    else:
        raise ValueError("Expected Nano 3.4r")
    json.dump(result, sys.stdout, allow_nan=False)
