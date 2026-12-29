"""Offline, one process per completion. Caller owns model_session and grading."""

import hashlib
import json
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile
import time

from axiom_memory import plan_model
from axiom_resources import Planner
from evals.public import digest

# unsloth/Qwen3.5-35B-A3B-GGUF at bc014a17be43adabd7066b7a86075ff935c6a4e2
GGUF_SHA256 = "3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375"
GGUF_SIZE = 22_016_023_168
# ggml-org/llama.cpp b13368 macOS arm64, archive SHA-256
# 615d610946ca893197d29d6fe4fced29db4a65aafc06c6883617902cdf8b066c.
# Commit to both commands and all dylibs, including versioned aliases.
BINARY_DIGEST = "608d58128368f4393b036406cd5be78c5ff76f69cf0badfdfb4d4cdd7c0c68b3"


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_runtime(folder):
    files = [folder / "llama-tokenize", folder / "llama-completion", *folder.glob("*.dylib")]
    if len(files) != 37 or any(p.resolve(strict=True).parent != folder or not p.is_file()
                               or p.stat().st_size > 64 * 1024**2 for p in files):
        raise ValueError("Expected the reviewed llama.cpp b13368 macOS arm64 runtime.")
    if digest({p.name: _sha(p) for p in files}) != BINARY_DIGEST:
        raise ValueError("Unexpected llama.cpp binaries or libraries.")


def _identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns, stat.st_mtime_ns


def _run(command, work, stdin=None):
    # No inherited LLAMA_ARG_* flags, dynamic loader overrides, Hub tokens or persistent cache.
    env = {"HOME": str(work), "TMPDIR": str(work), "PATH": "/usr/bin:/bin",
           "LC_ALL": "C", "HF_HUB_OFFLINE": "1"}
    result = subprocess.run(command, input=stdin, stdin=subprocess.DEVNULL if stdin is None else None,
                            cwd=work, env=env, capture_output=True, timeout=300)
    if result.returncode:
        raise RuntimeError(f"{command[0].name} exited with status {result.returncode}.")
    return result


def _metrics(result, size, cap, wall):
    # b13368 prints an explicit EOS marker and two final newlines to stdout.
    answer = result.stdout.decode("utf-8", errors="replace").removesuffix("\n\n")
    marker = " [end of text]\n"
    stop = answer.endswith(marker)
    stats = result.stderr.decode("utf-8", errors="replace")
    total = re.search(r"common_perf_print:\s+total time\s*=\s*([\d.]+) ms /\s*(\d+) tokens", stats)
    decode = re.search(r"common_perf_print:\s+eval time\s*=\s*([\d.]+) ms /\s*(\d+) runs", stats)
    if not total or not decode:
        raise ValueError("Missing llama.cpp timing counters.")
    # The final sampled token (including EOS) is never fed back for evaluation.
    generated = int(total[2]) - size + 1
    seconds = float(total[1]) / 1000
    decode_ms = float(decode[1])
    if (not 1 <= generated <= cap or (not stop and generated != cap)
            or int(decode[2]) != generated - 1 or decode_ms > seconds * 1000 + 0.01
            or not 0 < seconds <= wall + 0.001):
        raise ValueError("Inconsistent llama.cpp timing or termination counters.")
    return dict(answer=answer.removesuffix(marker), seconds=seconds, wall_seconds=wall,
                generation_tokens=generated, prompt_tokens=size, finish_reason="stop" if stop else "length",
                decode_tps=1000 * int(decode[2]) / decode_ms if decode_ms > 0 else None,
                cumulative_child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def llama_rows(binary_dir: Path, gguf: Path, prompts: list[dict], cap: int, context: int):
    """Verify the pinned local GGUF once, then check exact tokenizer parity before each generation."""
    if type(cap) is not int or type(context) is not int or not (1 <= cap <= 384 and cap < context <= 2048):
        raise ValueError("Expected at most 384 generated tokens within a 2048-token context.")
    folder = binary_dir.resolve(strict=True)
    model = gguf.resolve(strict=True)
    identity = _identity(model)
    if not model.is_file() or identity[2] != GGUF_SIZE:
        raise ValueError("Expected the Qwen3.5-35B-A3B Q4_K_M GGUF.")
    plan_model(GGUF_SIZE, "text", context=context)
    planner = Planner()
    planner.before_load()
    _verify_runtime(folder)
    if _sha(model) != GGUF_SHA256:
        raise ValueError("Unexpected GGUF SHA-256.")
    common = ["--offline", "-m", str(model), "--no-escape"]
    waits_left = 18  # Shared by the entire packet, outside completion timing.
    for row in prompts:
        ids = row["ids"]
        if (not isinstance(ids, list) or not ids or len(ids) + cap > context
                or any(type(i) is not int or i < 0 for i in ids)):
            raise ValueError("Invalid prompt IDs or context overflow.")
        payload = row["rendered"].encode("utf-8")
        if not payload or len(payload) > 1024**2 or b"\0" in payload:
            raise ValueError("Invalid rendered prompt.")
        with tempfile.TemporaryDirectory(prefix="axiom-gguf-") as tmp:
            stage = Path(tmp)
            if _identity(model) != identity:
                raise ValueError("GGUF changed after verification.")
            _verify_runtime(folder)
            tokens = _run([folder / "llama-tokenize", *common, "--ids", "--stdin"], stage, payload)
            if json.loads(tokens.stdout) != ids:
                raise ValueError(f"GGUF prompt token mismatch for {row['id']}.")
            # --file strips a trailing newline. --binary-file preserves the exact template.
            prompt = stage / "prompt"
            prompt.write_bytes(payload)
            plan = planner(cap).check()
            # Stable allocated swap can outlive the model. Match the normal
            # Axiom low-profile chunk limit then, but pause on rising swap,
            # low free memory, power or thermal pressure.
            while plan.profile == "low" and plan.reason != "high swap use":
                if not waits_left or not isinstance(plan.reason, str) or "low power mode" in plan.reason:
                    raise RuntimeError(f"Large GGUF evaluation paused under resource pressure: {plan.reason}")
                print(f"GGUF waiting 10s under pressure: {plan.reason}", file=sys.stderr, flush=True)
                waits_left -= 1
                time.sleep(10)
                _verify_runtime(folder)
                plan = planner(cap).check()
            if _identity(model) != identity:
                raise ValueError("GGUF changed after verification.")
            batch, micro = (128, 128) if plan.profile == "low" else (512, 256)
            # A singleton final prompt batch is counted as decode by llama.cpp.
            if len(ids) > batch and len(ids) % batch == 1:
                batch -= 1
                micro = min(batch, micro)
            command = [folder / "llama-completion", *common, "--binary-file", str(prompt),
                       "--no-conversation", "--no-jinja", "--no-display-prompt", "--simple-io",
                       "--color", "off", "--no-context-shift", "--no-warmup", "--perf",
                       "-c", str(context), "-b", str(batch), "-ub", str(micro), "-ngl", "all",
                       "--temp", "0", "--seed", "42", "--repeat-last-n", "20",
                       "--repeat-penalty", "1.08", "-n", str(cap)]
            _verify_runtime(folder)
            start = time.perf_counter()
            result = _run(command, stage)
            wall = time.perf_counter() - start
            if _identity(model) != identity:
                raise ValueError("GGUF changed during generation.")
            metrics = _metrics(result, len(ids), cap, wall)
        yield dict(id=row["id"], prompt_ids_sha256=digest(ids), batch=batch, micro_batch=micro, **metrics)
