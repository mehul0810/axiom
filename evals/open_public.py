"""One offline backend per process on Axiom's pinned public packet."""
import argparse
from importlib.metadata import version
import hashlib
import json
from pathlib import Path
import platform
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from axiom.runtime.backend import (REPETITION_CONTEXT_SIZE, configure_offline_env, encode_chat, make_mlx_backend,
                                   make_repetition_processors)
from axiom_models import check_snapshot, resolve_model_path
from axiom_resources import Planner, model_session
from evals import public
from evals.public_worker import CAP, CONTEXT


def lifetime_peak_bytes():
    """Darwin rusage_info_v4, ri_lifetime_max_phys_footprint, including load."""
    if sys.platform != "darwin":
        return None
    import ctypes
    import os
    try:
        data = (ctypes.c_uint64 * 37)()
        call = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
        # A 16-byte UUID precedes the 35 words. The 29th is lifetime peak.
        if call(os.getpid(), 4, ctypes.byref(data)) == 0 and data[30] > 0:
            return data[30]
    except (OSError, AttributeError):
        pass
    return None


def prompts_for(tokenizer, prompts, cap=CAP):
    for row in prompts:
        messages = [{"role": "user", "content": row["prompt"]}]
        ids = encode_chat(tokenizer, messages)
        if len(ids) + cap > CONTEXT:
            raise ValueError("Prompt exceeds shared budget")
        yield dict(id=row["id"], messages=messages, ids=ids,
                   rendered=tokenizer.decode(ids, skip_special_tokens=False,
                                             clean_up_tokenization_spaces=False))


def mlx_rows(model, tokenizer, generate, prompts, planner, worker_class, cap=CAP, context=CONTEXT):
    import mlx.core as mx
    from axiom.runtime.hardware import footprint
    processors = make_repetition_processors()
    # Both paths get the same greedy decoding, penalty and resource ceiling.
    # No answers, tool permissions or context can carry across public cases.
    for row in prompts:
        requested = time.perf_counter()
        plan = planner(cap).check()
        planned = time.perf_counter()
        step = plan.prefill_step_size
        ids = row["ids"]
        if plan.profile == "low" and len(ids) + cap > CONTEXT:
            raise ValueError("Low resource profile exceeds safe input budget")
        tokens, pieces, observed = [], [], []
        worker = None
        mx.synchronize()
        mx.reset_peak_memory()
        start = time.perf_counter()

        first_text = None

        def observe(*args, **kwargs):
            nonlocal first_text
            observed.append((kwargs['prompt'], kwargs['prefill_step_size']))
            for response in generate(*args, **kwargs):
                if not tokens:
                    times.append(time.perf_counter())
                if first_text is None and response.text:
                    first_text = time.perf_counter()
                tokens.append(response.token)
                yield response

        times = []
        if worker_class:
            worker = worker_class(observe, processors, context)
            for piece, finish in worker(model, tokenizer, row["messages"], cap,
                                        prefill_step_size=step, cache_token="new",
                                        context_limit=min(context, CONTEXT) if plan.profile == "low" else None):
                pieces.append(piece)
        else:
            if encode_chat(tokenizer, row["messages"]) != ids:
                raise ValueError("Inconsistent native prompt")
            for response in observe(model, tokenizer, prompt=ids, max_tokens=cap,
                                    logits_processors=processors, prefill_step_size=step):
                pieces.append(response.text)
                finish = response.finish_reason
            del response
        mx.synchronize()
        end = time.perf_counter()
        # A fresh worker cannot reuse any earlier case. Reassemble the exact
        # checkpointed prefix and the suffix actually passed to MLX.
        [(suffix, actual_step)] = observed
        pending = worker.cache._pending if worker else None
        prefix = list(pending[2]) if pending else []
        if worker:
            worker.clear()
        del pending
        if prefix + list(suffix) != ids:
            raise ValueError("Unexpected model input")
        if not 1 <= len(tokens) <= cap:
            raise ValueError("Generation count outside the packet budget")
        try:
            physical = footprint() if sys.platform == "darwin" else None
        except (OSError, AttributeError, RuntimeError):
            physical = None
        yield dict(id=row["id"], answer="".join(pieces), finish_reason=finish,
                   prompt_ids_sha256=public.digest(ids), prompt_tokens=len(ids),
                   token_hash=public.digest(tokens), generation_tokens=len(tokens),
                   seconds=end-start, ttft=times[0]-start, step=actual_step,
                   planner_ceiling=step, checkpoint_tokens=len(prefix),
                   planner_s=planned-requested, profile=plan.profile,
                   request_to_text_s=first_text-requested if first_text is not None else None,
                   request_s=end-requested, footprint_bytes=physical,
                   lookup=dict(getattr(model, "axiom_lookup_stats", {})),
                   decode_tps=(len(tokens)-1)/(end-times[0]) if len(tokens)>1 else None,
                   peak_mlx_bytes=mx.get_peak_memory(), active_bytes=mx.get_active_memory(),
                   allocator_bytes=mx.get_cache_memory(),
                   peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run(args):
    configure_offline_env()
    cap = 1024 if args.long_code else CAP
    cases = public.packet(public.CACHE, expanded=args.expanded or args.long_code)
    if args.long_code:
        cases = [case for case in cases if case["suite"] == "polyglot"]
    prompts = [dict(id=c["id"], prompt=c["prompt"]) for c in cases]
    started = time.perf_counter()
    key, path, spec = resolve_model_path(args.model, capability="chat")
    verified = time.perf_counter() - started
    if spec["max_context"] < CONTEXT:
        raise ValueError("Insufficient model context")
    planner = Planner("balanced")
    report = dict(engine=args.engine, model=key, revision=spec["revision"],
                  packet=public.digest(prompts), cap=cap, context=CONTEXT,
                  os=platform.mac_ver()[0], verification_s=verified,
                  packages={p: version(p) for p in ("mlx", "mlx-lm", "transformers")})
    protocol = public.compare(cases, expanded=args.expanded, check_only=True)
    report.update(protocol="polyglot-1024-v1" if args.long_code else protocol["protocol"], modules=protocol["modules"],
                  decoding="greedy", thinking=False, repetition_penalty=1.08,
                  repetition_window=REPETITION_CONTEXT_SIZE)
    for module in (Path(__file__), Path(__file__).with_name("llama_compare.py")):
        report["modules"][module.name] = hashlib.sha256(module.read_bytes()).hexdigest()
    rows = []
    with model_session("benchmark", planner=planner):
        check_snapshot(path, spec)
        if args.engine == "llama":
            from evals.llama_compare import BINARY_DIGEST, GGUF_SHA256, llama_rows
            report.update(gguf_sha256=GGUF_SHA256, llama_binary_digest=BINARY_DIGEST,
                          llama_build="b13368", gguf_repo="unsloth/Qwen3.5-35B-A3B-GGUF",
                          gguf_revision="bc014a17be43adabd7066b7a86075ff935c6a4e2")
            from transformers import AutoTokenizer
            if not args.bin_dir or not args.gguf or spec["revision"] != "1e20fd8d42056f870933bf98ca6211024744f7ec":
                raise ValueError("Supply the pinned 35B MLX tokenizer, --bin-dir and --gguf")
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
            prepared = list(prompts_for(tokenizer, prompts, cap))
            results = llama_rows(args.bin_dir, args.gguf, prepared, CAP, CONTEXT)
        else:
            import mlx.core as mx
            from axiom_daemon import DaemonStream
            if args.engine == "axiom":
                import axiom_cache
                import axiom_daemon
                for module in (axiom_cache, axiom_daemon):
                    source = Path(module.__file__)
                    report["modules"][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
            from axiom.runtime import backend, moe, residency
            for module in (backend, moe, residency):
                source = Path(module.__file__)
                report["modules"][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
            options = moe.chat_options(spec) if args.engine == "axiom" and not args.unpacked else {}
            revision = options.get("inference_revision")
            report["packed"] = moe.supported(revision, "gpu", mx)
            load, release, generate = make_mlx_backend(path, **options)
            mx.reset_peak_memory()
            start = time.perf_counter()
            model, tokenizer = load()
            mx.synchronize()
            report.update(model_type=getattr(model, "model_type", None),
                          load_s=time.perf_counter()-start, device=mx.device_info()["device_name"],
                          loaded_bytes=mx.get_active_memory(), load_peak_bytes=mx.get_peak_memory())
            if getattr(model, "axiom_mapped_bytes", 0):
                from axiom.runtime import metal_rows
                report["mapped_bytes"] = model.axiom_mapped_bytes
                for source in (Path(metal_rows.__file__), Path(metal_rows.extension().__file__),
                               Path(metal_rows.__file__).parent / "metal" / "gather.cpp",
                               Path(metal_rows.__file__).parent / "metal" / "power.mm"):
                    report["modules"][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
            if getattr(model, "axiom_mapped_layers", 0):
                from axiom.runtime import scheduling, speculation
                import axiom_resources
                report.update(mapped_layers=model.axiom_mapped_layers, utility_qos=model.axiom_utility_qos)
                runtime = Path(scheduling.__file__).parent
                for source in (runtime / "ane.m", runtime / "ane.py", runtime / "orchestration.py",
                               runtime / "draft.py", ROOT / "evals/draft_features.py",
                               ROOT / "evals/build_ane.py", ROOT / "local/ane59/score"):
                    if source.is_file():
                        report["modules"][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
                for module in (scheduling, speculation, axiom_resources):
                    source = Path(module.__file__)
                    report["modules"][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
            prepared = list(prompts_for(tokenizer, prompts, cap))
            list(generate(model, tokenizer, prompt=encode_chat(tokenizer, [dict(role="user", content="Hi")]),
                          max_tokens=4))
            if getattr(model, "axiom_mapped_bytes", 0) and hasattr(metal_rows.extension(), "metal_info"):
                report["metal_backend"] = metal_rows.extension().metal_info()
            results = mlx_rows(model, tokenizer, generate, prepared, planner,
                               None if args.engine == "native" else DaemonStream, cap)
            warmup = model.axiom_stats() if report["packed"] and hasattr(model, "axiom_stats") else {}
        cpu_start = time.process_time()
        for item, expected in zip(results, prepared, strict=True):
            if item["prompt_ids_sha256"] != public.digest(expected["ids"]):
                raise ValueError("Input token mismatch")
            rows.append(item)
            print(args.engine, len(rows), item["id"], item["generation_tokens"],
                  round(item["seconds"], 3), file=sys.stderr, flush=True)
        if args.engine != "llama":
            report["process_cpu_s"] = time.process_time() - cpu_start
            report["peak_physical_bytes"] = lifetime_peak_bytes()
            report["peak_process_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if warmup:
                totals = model.axiom_stats()
                report["schedule"] = {key: totals[key] - value for key, value in warmup.items()}
            del model, tokenizer
            release()
    report["scores"] = public.grade(cases, rows)
    report["rows"] = rows
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("native", "axiom", "llama"))
    parser.add_argument("--model", default="qwen35-35b-a3b")
    parser.add_argument("--bin-dir", type=Path)
    parser.add_argument("--gguf", type=Path)
    packet = parser.add_mutually_exclusive_group()
    packet.add_argument("--expanded", action="store_true")
    packet.add_argument("--long-code", action="store_true", help="Separate MLX Python test with 1024 output tokens")
    parser.add_argument("--unpacked", action="store_true", help="Use original MLX projections in the Axiom arm")
    args = parser.parse_args()
    if args.long_code and args.engine == "llama":
        parser.error("The pinned llama.cpp control is limited to 384 generated tokens.")
    if args.unpacked and args.engine != "axiom":
        parser.error("--unpacked requires the Axiom arm.")
    print(json.dumps(run(args), indent=2))
