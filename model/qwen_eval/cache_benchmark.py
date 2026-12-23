"""Paired Qwen3.5 prefill timing. Run from the repository root and capture stdout."""
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
import time
from importlib.metadata import version

import speed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from axiom_cache import PromptCache
from axiom_chat import prepare_prompt

QUESTIONS = ("elm " * 1000 + "Reply only with Ash.", "Reply with one tree name.")
SCHEDULE = (False, True, True, False, False, True)
MODEL = "qwen35-4b"
CAP = 16


def trial(mx, model, tokenizer, generate, cached, step):
    history, results = [], []
    cache = PromptCache()
    for text in QUESTIONS:
        mx.synchronize()
        mx.reset_peak_memory()
        start = time.perf_counter()
        ids, kept, removed = prepare_prompt(tokenizer, history, text, CAP)
        messages = kept + [dict(role="user", content=text)]
        if cached:
            stream = cache.stream(model, tokenizer, generate, ids, CAP, messages,
                                  trimmed=bool(removed), prefill_step_size=step)
        else:
            stream = generate(model, tokenizer, prompt=ids, max_tokens=CAP, prefill_step_size=step)
        first = next(stream)
        ttft = time.perf_counter() - start
        rows = [first, *stream]
        if cached:
            cache.commit()
        mx.synchronize()
        elapsed = time.perf_counter() - start
        results.append(dict(prompt=len(ids), reused=cache.reused_tokens,
                            tokens=[x.token for x in rows], ttft_ms=round(ttft * 1000, 2),
                            total_ms=round(elapsed * 1000, 2), peak_bytes=mx.get_peak_memory(),
                            active_bytes=mx.get_active_memory()))
        if removed or rows[-1].finish_reason != "stop":
            raise ValueError("Unexpected truncation or incomplete response")
        history = messages + [dict(role="assistant", content="".join(x.text for x in rows).strip())]
        del first, rows, stream
    return results


def measure(mx, model, tokenizer, generate, step):
    baseline = trial(mx, model, tokenizer, generate, False, step)
    samples, summary = [], []
    for cached in (True, *SCHEDULE):
        turns = trial(mx, model, tokenizer, generate, cached, step)
        for i, (actual, expected) in enumerate(zip(turns, baseline)):
            if (actual["tokens"] != expected["tokens"] or actual["prompt"] != expected["prompt"]
                    or actual["reused"] != (1010 if cached and i == 1 else 0)):
                raise ValueError("Unexpected tokens, prompt length or prefix reuse")
        samples.append(dict(cached=cached, turns=turns))
    warmup = samples.pop(0)
    for cached in (False, True):
        for i in range(2):
            rows = [s["turns"][i] for s in samples if s["cached"] == cached]
            summary.append(dict(cached=cached, turn=i + 1,
                                median_ttft_ms=median(x["ttft_ms"] for x in rows),
                                median_total_ms=median(x["total_ms"] for x in rows),
                                max_peak_bytes=max(x["peak_bytes"] for x in rows),
                                max_active_bytes=max(x["active_bytes"] for x in rows)))
    return dict(step=step, warmups=[dict(cached=False, turns=baseline), warmup],
                trials=samples, summary=summary)


def main():
    os.environ.update(speed.OFFLINE)
    import mlx.core as mx
    mx.set_default_device(mx.gpu)
    from mlx_lm import load, stream_generate

    path, _ = speed.verify_model(MODEL)
    model, tokenizer = load(str(path), trust_remote_code=False,
                            tokenizer_config={"trust_remote_code": False, "local_files_only": True})
    mx.eval(model.parameters())
    sources = [Path(__file__), Path(speed.__file__), ROOT / "axiom_cache.py", ROOT / "axiom_chat.py"]
    report = dict(model=MODEL, revision=speed.MODELS[MODEL][0], snapshot=speed.MODELS[MODEL][1],
                  python=platform.python_version(), platform=platform.platform(),
                  device=mx.device_info().get("device_name"), cap=CAP,
                  versions={name: version(name) for name in speed.VERSIONS},
                  source_sha256={p.name: speed.run.digest(p) for p in sources})
    report["runs"] = [measure(mx, model, tokenizer, stream_generate, step) for step in (2048, 128)]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
