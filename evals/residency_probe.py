"""Matched post-request footprint probe for the pinned public 35B packet."""
import argparse
import ctypes
import json
import os
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from axiom.runtime.backend import configure_offline_env, encode_chat, make_mlx_backend
from axiom.runtime.moe import chat_options
from axiom_models import check_snapshot, resolve_model_path
from axiom_resources import Planner, model_session
from evals import public
from evals.open_public import mlx_rows, prompts_for

POSITIONS = (22, 0, 9, 18, 30, 42, 64)


def footprint():
    # Darwin sys/resource.h rusage_info_v0 has a UUID and ten uint64s.
    # ri_phys_footprint is the eighth uint64 after the 16-byte UUID.
    buf = (ctypes.c_uint64 * 12)()
    if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 0, ctypes.byref(buf)):
        raise RuntimeError("macOS process footprint unavailable")
    return buf[9]


def probe(reference):
    configure_offline_env()
    import mlx.core as mx
    from axiom_daemon import DaemonStream

    _, path, spec = resolve_model_path("qwen35-35b-a3b", capability="chat")
    if (reference["protocol"] != "axiom-public-expanded-v1" or reference["engine"] != "axiom"
            or reference["revision"] != spec["revision"] or len(reference["rows"]) != 70):
        raise ValueError("Expected a full matched Axiom 35B reference")
    cases = public.packet(public.CACHE, expanded=True)
    planner = Planner()
    with model_session("benchmark", planner=planner):
        check_snapshot(path, spec)
        load, release, generate = make_mlx_backend(path, **chat_options(spec))
        model, tokenizer = load()
        try:
            mx.synchronize()
            loaded = footprint()
            prompts = list(prompts_for(tokenizer, [cases[i] for i in POSITIONS]))
            warmup = encode_chat(tokenizer, [dict(role="user", content="Hi")])
            list(generate(model, tokenizer, prompt=warmup, max_tokens=4))
            samples = []
            tokens = seconds = 0
            rows = mlx_rows(model, tokenizer, generate, prompts, planner, DaemonStream)
            for i, row in zip(POSITIONS, rows, strict=True):
                expected = reference["rows"][i]
                for key in ("id", "prompt_ids_sha256", "step", "token_hash", "generation_tokens", "finish_reason"):
                    if row[key] != expected[key]:
                        raise ValueError(f"Reference mismatch at index {i} for {key}")
                samples.append(footprint())
                tokens += row["generation_tokens"]
                seconds += row["seconds"]
            return dict(loaded=loaded, post_request=samples, median_bytes=median(samples),
                        tokens=tokens, seconds=seconds, schedule=model.axiom_stats())
        finally:
            del model, tokenizer
            release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    print(json.dumps(probe(json.loads(parser.parse_args().reference.read_text()))))
