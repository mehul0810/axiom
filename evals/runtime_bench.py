"""Paired offline MLX and Axiom daemon inference. No network, tools or socket traffic."""
import argparse
from copy import deepcopy
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from axiom.runtime.backend import (encode_chat, make_mlx_backend, make_repetition_processors,
                                   REPETITION_CONTEXT_SIZE)
from axiom_models import check_snapshot, resolve_model_path
from axiom_resources import model_session

CAP = 48
ENGINES = ("native", "native-cache", "daemon")
CASES = {
    "inventory": (
        "Use these stock records.\n" + "".join(f"Item {i} has {i+9} units.\n" for i in range(120))
        + "How many units of item 42? Respond with only the number.",
        "Give counts for items 21 through 25 as comma-separated numbers only.",
        ("51", "30,31,32,33,34"),
    ),
    "short": ("Return only the word amber.", "Return only the previous word in uppercase.",
              ("amber", "AMBER")),
}


def native_stream(model, tokenizer, messages, cap, generate, processors, step, saved):
    """MLX's own prompt-cache prefill, with an exact append-only prefix supplied by the caller."""
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.models.cache import make_prompt_cache
    ids = encode_chat(tokenizer, messages)
    cache = None
    if saved is not None and len(ids) > REPETITION_CONTEXT_SIZE:
        if not saved:
            prefix = encode_chat(tokenizer, messages, add_generation_prompt=False)
            prefix = list(prefix[:max(0, len(ids) - REPETITION_CONTEXT_SIZE)])
            if not prefix or ids[:len(prefix)] != prefix:
                raise ValueError("No safe native cache prefix")
            cache = make_prompt_cache(model)
            list(generate_step(mx.array(prefix), model, prompt_cache=cache, max_tokens=0,
                               prefill_step_size=step))
            saved.update(prefix=prefix, cache=cache)
            cache = deepcopy(cache)
        else:
            prefix, cache = saved["prefix"], saved.pop("cache")
            if ids[:len(prefix)] != prefix or len(ids) - len(prefix) < REPETITION_CONTEXT_SIZE:
                raise ValueError("Not an append-only follow-up")
        ids = ids[len(prefix):]
    return generate(model, tokenizer, prompt=ids, max_tokens=cap, logits_processors=processors,
                    prefill_step_size=step, prompt_cache=cache)


def trial(mx, model, tokenizer, generate, engine, case, step, worker_factory):
    messages = []
    records = []
    processors = make_repetition_processors()
    saved = {} if engine == "native-cache" else None
    token = "new"

    def observe(*args, **kwargs):
        for response in generate(*args, **kwargs):
            if not tokens:
                first.append(perf_counter() - start)
            tokens.append(response.token)
            yield response

    worker = worker_factory(observe, processors, 8192) if engine == "daemon" else None
    for turn, text in enumerate(CASES[case][:2]):
        messages.append(dict(role="user", content=text))
        ids = encode_chat(tokenizer, messages)
        tokens, first, parts = [], [], []
        reused = len(saved["prefix"]) if saved else 0
        mx.synchronize()
        mx.clear_cache()
        mx.reset_peak_memory()
        start = perf_counter()
        if worker:
            for piece, finish in worker(model, tokenizer, messages, CAP, prefill_step_size=step,
                                        cache_token=token):
                parts.append(piece)
            meta = worker.commit()
            token = meta.get("cache_token", "new")
            reused = meta.get("reused_tokens", 0)
        else:
            for response in native_stream(model, tokenizer, messages, CAP, observe, processors, step, saved):
                parts.append(response.text)
                finish = response.finish_reason
        mx.synchronize()
        elapsed = perf_counter() - start
        answer = "".join(parts).strip()
        records.append(dict(engine=engine, case=case, turn=turn, prompt=len(ids), reused=reused,
                            prompt_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                            tokens=tokens, finish=finish, answer=answer,
                            correct=finish == "stop" and answer.replace(", ", ",") == CASES[case][2][turn],
                            first_ms=round(first[0]*1000, 2), total_ms=round(elapsed*1000, 2),
                            peak_bytes=mx.get_peak_memory(), active_bytes=mx.get_active_memory()))
        messages.append(dict(role="assistant", content=answer))
    return records


def run(key, repeats, engines, factory):
    key, path, spec = resolve_model_path(key, capability="chat")
    with model_session("benchmark") as plan:
        check_snapshot(path, spec)
        load, release, generate = make_mlx_backend(path)
        import mlx.core as mx
        start = perf_counter()
        model, tokenizer = load()
        result = dict(model=key, repeats=repeats, revision=spec["revision"],
                      device=mx.device_info()["device_name"], os=platform.mac_ver()[0],
                      packages={p: version(p) for p in ("mlx", "mlx-lm", "transformers")},
                      load_s=perf_counter()-start, step=plan.prefill_step_size, rows=[])
        try:
            list(generate(model, tokenizer, prompt=encode_chat(tokenizer, [dict(role="user", content="Hi")]),
                          max_tokens=4))
            for index in range(repeats):
                order = list(engines)
                n = index % len(order)
                for case in CASES:
                    for engine in order[n:] + order[:n]:
                        rows = trial(mx, model, tokenizer, generate, engine, case,
                                     plan.prefill_step_size, factory)
                        result["rows"].extend(dict(row, repeat=index) for row in rows)
        finally:
            del model, tokenizer
            release()
    return result


def validate(report, reference=None):
    """Require complete trials, exact parity and an actual cache hit on the long case."""
    repeats = report["repeats"]
    rows = report["rows"]
    if len(rows) != len(ENGINES) * len(CASES) * 2 * repeats:
        raise ValueError("Missing or extra observations")
    for case in CASES:
        for turn in range(2):
            group = [r for r in rows if r["case"] == case and r["turn"] == turn]
            if {(r["engine"], r["repeat"]) for r in group} != {
                    (e, i) for e in ENGINES for i in range(repeats)}:
                raise ValueError("Incomplete paired trial")
            outputs = {(r["prompt_hash"], tuple(r["tokens"]), r["finish"], r["answer"]) for r in group}
            if len(outputs) != 1:
                raise ValueError(f"Parity failed for {case} turn {turn}")
            if reference:
                old = reference[case][turn]
                if outputs != {(old["prompt_hash"], tuple(old["tokens"]), old["finish"], old["answer"])}:
                    raise ValueError(f"Previous Axiom output changed for {case} turn {turn}")
            if not all(r["correct"] for r in group):
                raise ValueError(f"Incorrect answer for {case} turn {turn}")
            if case == "inventory" and turn == 1:
                hits = {r["reused"] for r in group if r["engine"] != "native"}
                if len(hits) != 1 or min(hits) <= 0:
                    raise ValueError("Missing or unmatched prefix reuse")


if __name__ == "__main__":
    from axiom_daemon import DaemonStream
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["qwen35-4b", "qwen35-9b"])
    parser.add_argument("--repeats", type=int, choices=range(1, 11), default=3)
    args = parser.parse_args()
    report = run(args.model, args.repeats, ENGINES, DaemonStream)
    print(json.dumps(report, indent=2))
    baseline = json.loads(Path(__file__).with_name("runtime_eb57082.json").read_text())
    reference = baseline["models"].get(report["revision"])
    if reference is None:
        print("No previous Axiom reference for this revision. Checking native parity only.", file=sys.stderr)
    validate(report, reference)
