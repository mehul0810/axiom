"""Run the frozen text-only packet against one local MLX-LM model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version

ROOT = Path(__file__).resolve().parent
CONTEXT = 2048
PINS = {
    "cases.json": "07f3886fa78c83cbc8e4a37d462967a9fee3fa1d18bbda1595995f05150e5588",
    "RUBRIC.md": "1911dd8b12d45b2e1541d12b65c0583c61413c522f254aa266d526b61d8df97e",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def packet():
    for name, expected in PINS.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen packet changed: {name}")
    return json.loads((ROOT / "cases.json").read_text(encoding="utf-8"))


def model_files(folder):
    if not folder.is_dir() or not (folder / "config.json").is_file():
        raise ValueError("Provide a local MLX model directory containing config.json")
    files = sorted(p for p in folder.iterdir()
                   if p.suffix in {".safetensors", ".json", ".jinja", ".model", ".txt"})
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("No local safetensors weights found")
    return {p.name: digest(p) for p in files}


def messages(row):
    result = []
    for question, reply in row["history"]:
        result.extend([dict(role="user", content=question),
                       dict(role="assistant", content=reply)])
    return result + [dict(role="user", content=row["prompt"])]


def measure(row, model, tokenizer, mx, stream_generate, cap):
    mx.reset_peak_memory()
    start = time.perf_counter()
    ids = tokenizer.apply_chat_template(messages(row), tokenize=True,
                                        add_generation_prompt=True, enable_thinking=False)
    if not ids or len(ids) + cap > CONTEXT:
        raise ValueError(f"{row['id']} would exceed the context budget or has no prompt")
    encoded = time.perf_counter()
    pieces = []
    first = last = first_text = None
    tokens = 0
    # MLX-LM 0.32.2 yields once per sampled token, including a final EOS
    # even when its visible text is empty. No sampler means greedy argmax.
    for response in stream_generate(model, tokenizer, prompt=ids, max_tokens=cap):
        now = time.perf_counter()
        if first is None:
            first = now
        if response.text and first_text is None:
            first_text = now
        pieces.append(response.text)
        tokens += 1
        last = now
    end = time.perf_counter()
    if not tokens or response.finish_reason not in ("length", "stop"):
        raise ValueError("Missing terminal generation event")
    if response.prompt_tokens != len(ids) or tokens != response.generation_tokens or tokens > cap:
        raise ValueError("Inconsistent stream token counts")
    eos = response.finish_reason == "stop"
    return dict(id=row["id"], answer="".join(pieces), finish_reason=response.finish_reason,
                prompt_tokens=len(ids), prompt_ids_sha256=hashlib.sha256(
                    json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
                generation_tokens=tokens, non_eos_tokens=tokens - int(eos),
                seconds=end-start, template_seconds=encoded-start,
                ttft_seconds=first-start, stream_ttft_seconds=first-encoded,
                first_text_seconds=None if first_text is None else first_text-start,
                decode_tokens_s=(tokens-1)/(last-first) if tokens > 1 and last > first else None,
                generation_tps=response.generation_tps, prompt_tps=response.prompt_tps,
                mlx_peak_bytes=mx.get_peak_memory(),
                process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def snapshot(path, report):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    temp.replace(path)


def worker(args, path):
    report = dict(status="incomplete", packet=PINS, revision_label=args.revision,
                  runner_sha256=digest(Path(__file__)), platform=platform.platform(),
                  python=platform.python_version(), device="gpu", context_ceiling=CONTEXT,
                  max_tokens=args.max_tokens, temperature=0, enable_thinking=False,
                  timeout_seconds=args.timeout, cases=[])
    try:
        rows = packet()
        report["model_files_sha256"] = model_files(args.model)
        config = json.loads((args.model / "config.json").read_text())
        report["model_type"] = config.get("model_type")
        report["quantization"] = config.get("quantization", config.get("quantization_config"))
        report["versions"] = {k: version(k) for k in ("mlx", "mlx-lm", "transformers", "tokenizers")}
        snapshot(path, report)
        import mlx.core as mx
        from mlx_lm import load, stream_generate

        mx.set_default_device(mx.gpu)
        mx.reset_peak_memory()
        start = time.perf_counter()
        model, tokenizer = load(str(args.model), lazy=False, trust_remote_code=False,
                                tokenizer_config={"trust_remote_code": False, "local_files_only": True})
        mx.eval(model.parameters())
        mx.synchronize()
        report["load_seconds"] = time.perf_counter() - start
        report["mlx_peak_bytes"] = mx.get_peak_memory()
        report["load_mlx_peak_bytes"] = report["mlx_peak_bytes"]
        for row in rows:
            report["current_case"] = row["id"]
            snapshot(path, report)
            result = measure(row, model, tokenizer, mx, stream_generate, args.max_tokens)
            report["cases"].append(result)
            report["mlx_peak_bytes"] = max(report["mlx_peak_bytes"], result["mlx_peak_bytes"])
            report["process_peak_rss_bytes"] = result["process_peak_rss_bytes"]
            print(f"Recorded {row['id']} ({result['generation_tokens']} tokens)", flush=True)
        del report["current_case"]
        snapshot(path, report)
        if packet() != rows or model_files(args.model) != report["model_files_sha256"]:
            raise ValueError("Model files or evaluation packet changed during evaluation")
        report["status"] = "complete"
    except Exception as exc:
        report["failure"] = dict(type=type(exc).__name__, message=str(exc)[:1000])
    snapshot(path, report)
    return 0 if report["status"] == "complete" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local model directory")
    parser.add_argument("--revision", required=True, help="recorded label, not a remote lookup")
    parser.add_argument("--output", type=Path, required=True, help="new JSON file")
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--timeout", type=int, default=900, help="whole-run deadline in seconds")
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= 512 or not 1 <= args.timeout <= 3600:
        parser.error("use 1–512 reply tokens and a 1–3600 second timeout")
    args.model = args.model.resolve()
    output = args.output
    if not args.revision.strip() or args.model in output.resolve().parents:
        parser.error("supply a nonempty revision and keep the report outside the model directory")
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        parser.error("choose a new output file in an existing directory")
    # Launch a fresh interpreter even for sequential comparisons. The supervisor
    # stays outside MLX so a blocked native call cannot swallow the deadline.
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    with tempfile.TemporaryDirectory() as tmp:
        progress = Path(tmp) / "progress.json"
        cmd = [sys.executable, "-B", "-c",
               "import run, sys; sys.exit(run._launch(sys.argv[1:]))",
               str(progress), str(args.model), args.revision, str(args.max_tokens), str(args.timeout)]
        try:
            proc = subprocess.run(cmd, env=env, cwd=ROOT, timeout=args.timeout)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = None
        report = json.loads(progress.read_text()) if progress.exists() else dict(
            packet=PINS, revision_label=args.revision, cases=[])
        if code != 0 or report.get("status") != "complete" or len(report["cases"]) != 24:
            report["status"] = "incomplete"
            report.setdefault("failure", dict(type="Timeout" if code is None else "WorkerExit",
                                              exit_code=code, timeout_seconds=args.timeout))
        with output.open("x", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
    print(f"{report['status']}: {len(report['cases'])}/24 cases in {output}")
    return 0 if report["status"] == "complete" else 1


def _launch(argv):
    progress, model, revision, cap, seconds = argv
    config = argparse.Namespace(model=Path(model), revision=revision,
                                max_tokens=int(cap), timeout=int(seconds))
    return worker(config, Path(progress))


if __name__ == "__main__":
    raise SystemExit(main())
