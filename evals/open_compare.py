"""Compare public reports locally. Never execute or print model replies."""
import argparse
import json
from pathlib import Path
import re
from statistics import median

GRADERS = ("public.py", "public_worker.py", "public_tasks.py", "public_repoqa.py",
           "public_code.py", "run.py", "checks.py")
PROTOCOL = ("os", "packages", "packet", "protocol", "revision", "cap", "context", "decoding",
            "thinking", "repetition_penalty", "repetition_window")
OUTPUT = ("answer", "finish_reason", "token_hash", "generation_tokens", "passed")


def swap_summary(samples):
    """Read macOS vm.swapusage output from a separate sampler."""
    values = [float(x) for x in re.findall(r"\bused\s*=\s*(\d+(?:\.\d+)?)M\b", samples)]
    if len(values) < 2:
        raise ValueError("Need at least two system swap samples in MiB")
    return dict(start_mib=values[0], peak_mib=max(values), end_mib=values[-1],
                growth_mib=max(values) - values[0], samples=len(values))


def adaptive_observed(run):
    if run["engine"] != "axiom" or run.get("packed") is not True:
        return False
    schedule = run.get("schedule", {})
    keys = ("sync_blocks", "tight_blocks", "short_pages", "medium_pages")
    if not all(type(schedule.get(k)) is int and schedule[k] >= 0 for k in keys):
        return False
    return schedule["sync_blocks"] > 0 and schedule["short_pages"] + schedule["medium_pages"] > 0


def residency_observed(run):
    schedule = run.get("schedule", {})
    calls, rows = schedule.get("expert_calls"), schedule.get("expert_rows")
    return (adaptive_observed(run) and type(calls) is int and type(rows) is int
            and 0 < calls <= rows < 256 * calls)


def compare(reference, run):
    if reference["engine"] != "axiom" or run["engine"] not in ("axiom", "native", "llama"):
        raise ValueError("Expected an Axiom reference and a supported comparison engine")
    if any(reference[key] != run[key] for key in PROTOCOL):
        raise ValueError("Public protocol or model revision differs")
    base, rows = reference["rows"], run["rows"]
    count = {"axiom-public-pilot-v1": 21, "axiom-public-expanded-v1": 70, "polyglot-1024-v1": 10}[run["protocol"]]
    if len(rows) != count or len(base) != count or len({r["id"] for r in base}) != count:
        raise ValueError("Incomplete public reports")
    gguf = run["engine"] == "llama"
    if not gguf and reference["device"] != run["device"]:
        raise ValueError("MLX devices differ")
    if any(reference["modules"][key] != run["modules"][key] for key in GRADERS):
        raise ValueError("Public grading modules differ")
    lost, gained, changed = [], [], []
    for old, new in zip(base, rows, strict=True):
        if any(old[k] != new[k] for k in ("id", "suite", "prompt_ids_sha256", "prompt_tokens")):
            raise ValueError("Mismatched public inputs")
        if not gguf and new["step"] != old["step"]:
            raise ValueError("MLX prefill steps differ")
        if type(old["passed"]) is not bool or type(new["passed"]) is not bool:
            raise ValueError("Invalid grade")
        if old["passed"] != new["passed"]:
            (lost if old["passed"] else gained).append(new["id"])
        if not gguf and any(old[k] != new[k] for k in OUTPUT):
            changed.append(new["id"])
    rates = [r["decode_tps"] for r in rows if r["generation_tokens"] > 32]
    result = dict(engine=run["engine"], packed=run.get("packed", False),
                  passed=sum(r["passed"] for r in rows), count=count, lost=lost, gained=gained,
                  changed_mlx_outputs=None if gguf else changed,
                  median_decode_tps=median(rates) if rates else None, rate_count=len(rates))
    elapsed = sum(r["seconds"] for r in rows)
    if gguf:
        result.update(internal_seconds=elapsed, wall_seconds=sum(r["wall_seconds"] for r in rows))
    else:
        result.update(generation_seconds=elapsed, peak_mlx_bytes=max(r["peak_mlx_bytes"] for r in rows))
    if not gguf and all("peak_rss_bytes" in row for row in rows):
        result["peak_rss_bytes"] = max(row["peak_rss_bytes"] for row in rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-residency", action="store_true")
    parser.add_argument("--require-adaptive", action="store_true")
    parser.add_argument("--require-packed", action="store_true")
    parser.add_argument("reference", type=Path)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.reference.read_text())
    failed = False
    found = adaptive = residency = False
    for path in args.reports:
        run = json.loads(path.read_text())
        comparison = compare(baseline, run)
        if comparison["engine"] == "axiom" and comparison["packed"] is True:
            found = True
            schedule = run.get("schedule", {})
            if schedule:
                comparison["schedule"] = schedule
                adaptive |= adaptive_observed(run)
                residency |= residency_observed(run)
        swap = path.with_suffix(".swap")
        if swap.is_file():
            samples = swap.read_text()
            comparison["system_swap"] = swap_summary(samples)
            gpu = [int(x) for x in re.findall(r'"Device Utilization %"=(\d+)', samples)]
            if gpu:
                comparison["system_gpu"] = dict(samples=len(gpu), median_pct=median(gpu))
        print(path.name, json.dumps(comparison))
        failed |= bool(comparison["changed_mlx_outputs"])
    if args.require_residency and not residency:
        parser.error("No demand-loaded expert rows observed")
    if args.require_adaptive and not adaptive:
        parser.error("No active adaptive schedule observed")
    if args.require_packed and not found:
        parser.error("No packed Axiom report found")
    raise SystemExit(int(failed))
