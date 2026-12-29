"""Cold and same-owner Qwen3.5 context checks. No persistent conversation."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from axiom.runtime.backend import configure_offline_env, encode_chat, make_mlx_backend, make_repetition_processors
from axiom.runtime.hardware import footprint
from axiom.runtime.moe import chat_options
from axiom_daemon import DaemonStream
from axiom_models import check_snapshot, resolve_model_path
from axiom_profiles import select_context_profile
from axiom_resources import Planner, model_session

CAP = 16
WINDOWS = (512, 2048, 4096, 8192, 16384)


def packet(tokenizer, window):
    """Use the largest whole number of filler lines that fits the window."""
    head = "The parcel identifier for Alder Pier is MARIGOLD.\n"
    tail = "What is the parcel identifier for Alder Pier? Reply with the identifier alone."
    lines = [f"Crate {i} reached Cedar Bay yesterday.\n" for i in range(window)]

    def build(n):
        messages = [dict(role="user", content=head + "".join(lines[:n]) + tail)]
        return messages, len(encode_chat(tokenizer, messages))

    start, stop = 0, window
    while start + 1 < stop:
        middle = (start + stop) // 2
        if build(middle)[1] + CAP <= window:
            start = middle
        else:
            stop = middle
    return build(start)


def measure(model, tokenizer, generate, planner, maximum, window):
    import mlx.core as mx

    def profile():
        return select_context_profile("auto", planner(CAP).check(), maximum)

    if profile()["context"] < window:
        return dict(window=window, skipped="planner or model context limit")
    messages, length = packet(tokenizer, window)
    tokens, trials, steps = [], [], []

    def observe(*args, **kwargs):
        steps.append(kwargs["prefill_step_size"])
        for response in generate(*args, **kwargs):
            tokens.append((response.token, response.finish_reason))
            yield response

    worker = DaemonStream(observe, make_repetition_processors(), maximum)
    ticket = "new"
    try:
        for i in range(2):
            plan = profile()
            if plan["context"] < window:
                return dict(window=window, skipped="context limit changed", trials=trials)
            tokens.clear()
            steps.clear()
            mx.synchronize()
            mx.reset_peak_memory()
            start = time.perf_counter()
            pieces = []
            for text, finish in worker(model, tokenizer, messages, CAP, cache_token=ticket,
                                       prefill_step_size=plan["prefill_step_size"],
                                       context_limit=plan["context"] if plan["profile"] == "low" else None):
                if not pieces:
                    first = time.perf_counter()
                pieces.append(text)
            mx.synchronize()
            end = time.perf_counter()
            if not tokens or finish not in ("stop", "length"):
                raise ValueError("Context probe received an incomplete response")
            [actual_step] = steps
            result = (tokens.copy(), "".join(pieces))
            if i == 0:
                cold, cold_step = result, actual_step
            elif cold_step != actual_step:
                return dict(window=window, skipped="prefill step changed", trials=trials)
            elif result != cold:
                raise ValueError(f"Context replay changed output at {window}")
            ticket = worker.commit().get("cache_token", "new")
            trials.append(dict(profile=plan["profile"], step=actual_step, planner_ceiling=plan["prefill_step_size"],
                               ttft=first-start, seconds=end-start, peak_mlx_bytes=mx.get_peak_memory(),
                               footprint_bytes=footprint(), exact_recall=result[1].strip() == "MARIGOLD",
                               reused_tokens=worker.cache.reused_tokens, cache=worker.cache.stats()))
        return dict(window=window, prompt_tokens=length, identical=True, trials=trials)
    finally:
        worker.clear()


def probe(windows):
    configure_offline_env()
    planner = Planner("performance")
    _, path, spec = resolve_model_path("qwen35-35b-a3b", capability="chat")
    with model_session("benchmark", planner=planner):
        check_snapshot(path, spec)
        load, release, generate = make_mlx_backend(path, **chat_options(spec))
        model, tokenizer = load()
        try:
            if not getattr(model, "axiom_mapped_layers", 0):
                raise ValueError("Expected the adaptive 35B backend")
            for window in windows:
                result = measure(model, tokenizer, generate, planner, spec["max_context"], window)
                print(json.dumps(result), flush=True)
        finally:
            del model, tokenizer
            release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=int, choices=WINDOWS, nargs="+", default=WINDOWS)
    probe(sorted(set(parser.parse_args().windows)))
