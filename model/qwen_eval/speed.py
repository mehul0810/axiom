"""Measure one pinned local model per process. Run serially, never concurrently."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import tempfile
import time

import run

LOCAL = run.ROOT.parents[1] / "local"
CAP = 128
TIMEOUT = 900
OFFLINE = dict(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
VERSIONS = {"mlx": "0.33.0", "mlx-metal": "0.33.0", "mlx-lm": "0.32.2",
            "transformers": "5.27.1", "tokenizers": "0.23.3"}
MEASURE_SHA = "63bce45689d5fa09f37669539d5539f87a86c94fa9de524c744a78b71864b1c5"
# Each pin covers the revision and canonical filename -> SHA-256 map, including templates.
MODELS = {
    "qwen35-4b": ("0e7ffd5c629ef7719d4cbc04069232580bfa9d9c",
                  "8712dfed9726b61d1f270fe6da284ccadc76dc8bdfce02ea2ba40a13a4133831"),
    "qwen3-4b": ("50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b",
                 "bb01cb32eb3fa95a2b027c7e2d86dc6183b143e2af953702a98874bffe8457e1"),
    "qwen35-2b": ("674aaa7240b91e8012fcad5d791b7dfe5ba90207",
                  "36904075d5f61c43178fcb5f0f9695af7ae2f3aa9b409b9ceb56eb7ca423e0ca"),
}
PROMPTS_SHA = "0dbf36da2c7206203ef475a627a595fb68af6d4ab514b4c6ccfd613ecad4671c"
PROMPTS = [
    dict(id="chat", history=[["I want to start a neighborhood seed library.",
                              "What equipment do you already have?"],
                             ["A wooden box, paper envelopes, and blank cards.", "Thanks."]],
         prompt="Suggest a simple borrowing system using those supplies. Use three short steps."),
    dict(id="python", history=[],
         prompt="Write a Python function to run-length encode a string into a list of (character, count) pairs. Include one example."),
    dict(id="sql", history=[],
         prompt="Given an SQLite table rainfall(day TEXT, town TEXT, mm REAL), show the two towns with the highest total rainfall. Break ties alphabetically and explain the query."),
]


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_prompts():
    if run.digest(run.ROOT / "run.py") != MEASURE_SHA or canonical(PROMPTS) != PROMPTS_SHA:
        raise ValueError("Timing inputs or shared runner changed")
    packet = run.packet()
    def user_text(rows):
        return {" ".join(m["content"].casefold().split())
                for r in rows for m in run.messages(r) if m["role"] == "user"}
    if len(packet) != 24 or user_text(packet) & user_text(PROMPTS):
        raise ValueError("Unexpected evaluation packet or overlapping prompts")


def verify_model(key):
    folder = LOCAL / "qwen-models" / key
    if folder.resolve() != folder or not folder.is_dir():
        raise ValueError("Require local unlinked model directory")
    entries = [p for p in folder.iterdir() if p.name != ".cache"]
    if any(p.is_symlink() or not p.is_file() for p in entries):
        raise ValueError("Unexpected model directory entry")
    files = run.model_files(folder)
    if {p.name for p in entries} != set(files) or canonical(files) != MODELS[key][1]:
        raise ValueError("Unexpected snapshot contents")
    return folder, files


def schedule():
    # Every prompt occupies each position once. Warmups are separate requests.
    for i in range(3):
        for row in PROMPTS[i:] + PROMPTS[:i]:
            yield i + 1, row


def summarize(samples):
    if [(s["repeat"], s["id"]) for s in samples] != [(i,r["id"]) for i,r in schedule()]:
        raise ValueError("Incomplete or out-of-order timing samples")
    result = {}
    for prompt in PROMPTS:
        rows = [s for s in samples if s["id"] == prompt["id"]]
        if len({s["prompt_ids_sha256"] for s in rows}) != 1:
            raise ValueError("Template or tokenization changed")
        stats = {"same_output": len({s["output_sha256"] for s in rows}) == 1}
        for field in ("seconds", "ttft_seconds", "first_text_seconds", "decode_tokens_s"):
            values = [s[field] for s in rows if s[field] is not None]
            stats[field] = dict(count=len(values), median=median(values) if values else None)
        result[prompt["id"]] = stats
    return result


def benchmark(report, measure, record):
    for group, requests in (("warmups", [(0,r) for r in PROMPTS]), ("samples", schedule())):
        for i, row in requests:
            sample = measure(row)
            sample["output_sha256"] = hashlib.sha256(sample.pop("answer").encode()).hexdigest()
            report[group].append(dict(sample, repeat=i))
            report["mlx_peak_bytes"] = max(report["mlx_peak_bytes"], sample["mlx_peak_bytes"])
            report["process_peak_rss_bytes"] = sample["process_peak_rss_bytes"]
            record()
    report["per_prompt"] = summarize(report["samples"])


def worker(key, progress):
    report = dict(status="incomplete", model=key, revision=MODELS[key][0],
                  speed_sha256=run.digest(Path(__file__)), measure_sha256=MEASURE_SHA,
                  prompts=PROMPTS, prompts_sha256=PROMPTS_SHA, packet=run.PINS,
                  versions=VERSIONS, python=platform.python_version(), platform=platform.platform(),
                  temperature=0, enable_thinking=False, device="gpu", max_tokens=CAP,
                  context_ceiling=run.CONTEXT, warmups=[], samples=[])
    def record():
        run.snapshot(progress, report)
    try:
        if any(os.environ.get(k) != v for k,v in OFFLINE.items()):
            raise ValueError("Missing offline settings")
        if {k: version(k) for k in VERSIONS} != VERSIONS:
            raise ValueError("Use the pinned local/qwen-env")
        verify_prompts()
        folder, files = verify_model(key)
        report["model_files_sha256"] = files
        record()
        import mlx.core as mx
        from mlx_lm import load, stream_generate

        mx.set_default_device(mx.gpu)
        mx.reset_peak_memory()
        start = time.perf_counter()
        model, tokenizer = load(str(folder), lazy=False, trust_remote_code=False,
                                tokenizer_config={"trust_remote_code": False, "local_files_only": True})
        mx.eval(model.parameters())
        mx.synchronize()
        report["load_seconds"] = time.perf_counter() - start
        report["mlx_peak_bytes"] = report["load_mlx_peak_bytes"] = mx.get_peak_memory()
        def measure(row):
            mx.synchronize()
            return run.measure(row, model, tokenizer, mx, stream_generate, CAP)
        benchmark(report, measure, record)
        verify_prompts()
        verify_model(key)
        if run.digest(Path(__file__)) != report["speed_sha256"]:
            raise ValueError("Timing script changed")
        report["status"] = "complete"
    except Exception as exc:
        report["failure"] = dict(type=type(exc).__name__, message=str(exc)[:500])
    record()
    return 0 if report["status"] == "complete" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file immediately under local/")
    args = parser.parse_args()
    path = args.output
    if (LOCAL.is_symlink() or path.parent.resolve() != LOCAL or path.suffix != ".json"
            or path.exists() or path.is_symlink()):
        parser.error("Choose a new local/*.json path")
    with tempfile.TemporaryDirectory() as temp:
        progress = Path(temp) / "speed.json"
        cmd = [sys.executable, "-B", "-c",
               "import speed,sys; sys.exit(speed.worker(sys.argv[1],speed.Path(sys.argv[2])))",
               args.model, str(progress)]
        try:
            code = subprocess.run(cmd, cwd=run.ROOT, env=dict(os.environ, **OFFLINE), timeout=TIMEOUT).returncode
        except subprocess.TimeoutExpired:
            code = None
        report = json.loads(progress.read_text()) if progress.is_file() else dict(model=args.model)
        if code != 0 or report.get("status") != "complete" or len(report.get("samples", [])) != 9:
            report["status"] = "incomplete"
            report.setdefault("failure", dict(type="Timeout" if code is None else "WorkerExit", code=code))
        with path.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    print(report["status"], path)
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
