"""Compare public reports locally. Never execute or print model replies."""
import argparse
import json
import math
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
    times = [int(t) for t in re.findall(r"^(\d+)$", samples, re.MULTILINE)]
    gaps = [b - a for a, b in zip(times, times[1:])]
    continuous = len(times) == len(values) and all(0 < gap <= 3 for gap in gaps)
    return dict(continuous=continuous, span_s=sum(gaps), start_mib=values[0], peak_mib=max(values), end_mib=values[-1],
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


def metal_observed(run):
    schedule = run.get("schedule", {})
    digest = run.get("modules", {}).get("_axiom_gather.so", "")
    return (residency_observed(run) and run.get("mapped_bytes", 0) > 0
            and re.fullmatch("[0-9a-f]{64}", digest) is not None
            and schedule.get("metal_calls") == schedule["expert_calls"])


def decode_steps(run):
    return sum(max(0, row["generation_tokens"] - 1) for row in run.get("rows", ()))


def recurrent_observed(run):
    # The pinned hybrid has a full attention layer every fourth layer.
    resident = 40 - run["mapped_layers"]
    recurrent = resident - resident // 4
    calls = run["schedule"].get("recurrent_calls")
    return (type(calls) is int and calls >= recurrent * max(1, decode_steps(run))
            and calls % recurrent == 0)


def prefill_observed(run):
    stats = run["schedule"]
    calls = stats.get("prefill_calls")
    if type(calls) is not int or calls <= 0 or calls + stats["direct_calls"] > stats["metal_calls"]:
        return False
    # The public packet uses a fresh cache and whole-chunk checkpoints.
    # MLX holds the last prompt token for its first sampling step.
    expected = 0
    for row in run["rows"]:
        step = row["step"]
        if type(step) is not int or not 1 <= step <= 2048:
            return False
        blocks, tail = divmod(row["prompt_tokens"] - 1, step)
        expected += blocks * (8 <= step < 128) + (8 <= tail < 128)
    return calls == expected * run["mapped_layers"]


def direct_observed(run):
    schedule = run.get("schedule", {})
    calls = schedule.get("direct_calls")
    layers = run.get("mapped_layers")
    # One mapped call per layer for each token after the first. Single-token
    # prefill tails can contribute more calls, so this is a lower bound.
    steps = decode_steps(run)
    return (metal_observed(run) and layers in (7, 8)
            and type(calls) is int and layers * max(1, steps) <= calls <= schedule["metal_calls"]
            and calls % layers == 0
            and 8 * calls <= schedule["expert_rows"])


def meets_target(result):
    rate = result.get("median_decode_tps")
    return (result.get("metal") is True and result["count"] == 70
            and result["changed_mlx_outputs"] == [] and rate is not None
            and rate >= 70 and result["peak_mlx_bytes"] < 17.5 * 2**30)


def meets_56_target(result):
    swap = result.get("system_swap", {})
    minimum_span = result.get("minimum_span_s")
    return (result.get("direct") is True and meets_target(result)
            and minimum_span is not None and 0 < minimum_span <= swap.get("span_s", 0) + 3
            and swap.get("continuous") is True and swap.get("growth_mib") == 0
            and result["median_decode_tps"] >= 80 and result["peak_mlx_bytes"] < 16 * 2**30)


def meets_57_target(result):
    """Require the requested speed, memory and first-token gains together."""
    return (meets_56_target(result) and result["median_decode_tps"] >= 85
            and result.get("fused_prefill") is True and result.get("recurrent") is True
            and 0 < result["first_token_s"] < result["reference_first_token_s"]
            and result["generation_seconds"] < result["reference_generation_s"])


def timing_summary(rows):
    """Separate generation, admission, and observable text. No reply content."""
    def distribution(key):
        values = sorted(r[key] for r in rows if r.get(key) is not None)
        if not values:
            return None
        if any(not math.isfinite(x) or x < 0 for x in values):
            raise ValueError(f"Invalid {key} measurement")
        return dict(count=len(values), p50=median(values), p95=values[math.ceil(.95*len(values))-1])

    result = {key: values for key in ("ttft", "planner_s", "request_to_text_s", "request_s", "footprint_bytes")
              if (values := distribution(key))}
    if all("request_s" in r for r in rows):
        result["total_request_s"] = sum(r["request_s"] for r in rows)
    return result


def runtime_peaks(run):
    """Keep distinct accounting domains. The helper is concurrent only for drafts."""
    rows = run["rows"]
    lookups = [r.get("lookup", {}) for r in rows]
    if any(r.get("scorer_failed") for r in lookups):
        return None
    child = max((r.get("scorer_peak_bytes", 0) for r in lookups), default=0)
    peaks = dict(physical=run.get("peak_physical_bytes"), rss=run.get("peak_process_rss_bytes"),
                 load=run.get("load_peak_bytes"), loaded=run.get("loaded_bytes"), mapped=run.get("mapped_bytes"))
    mlx = [run.get("load_peak_bytes"), *(r.get("peak_mlx_bytes") for r in rows)]
    if (not rows or type(child) is not int or child < 0
            or not all(type(n) is int and n > 0 for n in [*peaks.values(), *mlx])):
        return None
    peaks["mlx"] = max(mlx)
    peaks["physical"] += child
    return peaks


def reference_58(run):
    # The reference uses the 5.8 runtime with only measurement instrumentation.
    modules = run.get("modules", {})
    return (not run.get("metal_backend") and "split_calls" not in run.get("schedule", {})
            and modules.get("metal_rows.py") == "92541060002e1465e21a60036aa4fffe2624d3ecb484fd2802eef6d997d70b5e"
            and modules.get("moe.py") == "d3567948c271971053bdc9845094c32aead7525681961b6657a1015fb40332a0"
            and modules.get("backend.py") == "c7cd29aa886c44512418e60de806fd0f88fd5ce680950645c5987dfdbc90cbec"
            and modules.get("gather.cpp") == "5653ea3c5a8b0d7042421a3ae1731ccd42c92a6390ba75133b7f9d748887f88b"
            and direct_observed(run) and recurrent_observed(run) and prefill_observed(run))


def split_observed(run):
    blocks = 0
    for row in run["rows"]:
        full, tail = divmod(row["prompt_tokens"] - 1, row["step"])
        blocks += full * (row["step"] >= 128) + (tail >= 128)
    return blocks > 0 and run["schedule"].get("split_calls") == blocks * run["mapped_layers"]


def memory_check(reference, run, comparison):
    """Run after compare() has checked the packet, model, prompt hashes and steps."""
    before, after = runtime_peaks(reference), runtime_peaks(run)
    if (not before or not after or comparison["count"] != 70
            or comparison["changed_mlx_outputs"] != [] or not reference_58(reference)
            or not comparison.get("direct") or not comparison.get("fused_prefill")
            or not comparison.get("recurrent") or not run.get("metal_backend")
            or not split_observed(run)):
        return None
    return {key: after[key] - before[key] for key in before}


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
        result["profile"] = timing_summary(rows)
        if any(r.get("lookup") for r in rows):
            result["lookup"] = {key: sum(r.get("lookup", {}).get(key, 0) for r in rows)
                                for key in ("proposed", "accepted", "rejected", "discarded", "disabled")}
        result.update(generation_seconds=elapsed, peak_mlx_bytes=max(r["peak_mlx_bytes"] for r in rows))
        if all("ttft" in r for r in rows + base):
            result.update(first_token_s=sum(r["ttft"] for r in rows),
                          reference_first_token_s=sum(r["ttft"] for r in base),
                          reference_generation_s=sum(r["seconds"] for r in base))
    if not gguf and all("peak_rss_bytes" in row for row in rows):
        result["peak_rss_bytes"] = max(row["peak_rss_bytes"] for row in rows)
    if metal_observed(run):
        result.update(metal=True, mapped_bytes=run["mapped_bytes"])
        result["peak_mlx_bytes"] = max(result["peak_mlx_bytes"], run["load_peak_bytes"])
        result["meets_target"] = meets_target(result)
    if direct_observed(run):
        # Reject truncated sampling even when the remaining samples are contiguous.
        result.update(direct=True, mapped_layers=run["mapped_layers"],
                      minimum_span_s=run["verification_s"] + run["load_s"] + elapsed,
                      utility_qos=run["utility_qos"], process_cpu_s=run["process_cpu_s"])
        result["recurrent"] = recurrent_observed(run)
        result["fused_prefill"] = prefill_observed(run)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-59-memory", action="store_true")
    parser.add_argument("--require-57-target", action="store_true")
    parser.add_argument("--require-56-target", action="store_true")
    parser.add_argument("--require-direct", action="store_true")
    parser.add_argument("--require-55-target", action="store_true")
    parser.add_argument("--require-residency", action="store_true")
    parser.add_argument("--require-adaptive", action="store_true")
    parser.add_argument("--require-packed", action="store_true")
    parser.add_argument("reference", type=Path)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.reference.read_text())
    if args.require_55_target and (not residency_observed(baseline)
                                   or baseline["schedule"].get("metal_calls")):
        parser.error("Use the 5.4 demand reference for the Metal target")
    if (args.require_direct or args.require_56_target) and (
            not metal_observed(baseline) or baseline["schedule"].get("direct_calls")):
        parser.error("Use a 5.5 Metal reference")
    if args.require_57_target:
        if not direct_observed(baseline) or "prefill_calls" in baseline["schedule"]:
            parser.error("Use the 5.6 direct reference")
        samples = swap_summary(args.reference.with_suffix(".swap").read_text())
        span = baseline["verification_s"] + baseline["load_s"] + sum(r["seconds"] for r in baseline["rows"])
        if not samples["continuous"] or samples["span_s"] + 3 < span:
            parser.error("Interrupted 5.6 reference")
    memory = direct = target56 = target57 = False
    failed = False
    found = adaptive = residency = target = False
    for path in args.reports:
        run = json.loads(path.read_text())
        comparison = compare(baseline, run)
        if comparison["engine"] == "axiom" and comparison["packed"] is True:
            found = True
            if args.require_59_memory or run.get("metal_backend"):
                comparison["metal_backend"] = run.get("metal_backend")
                comparison["peak_bytes"] = runtime_peaks(run)
                delta = memory_check(baseline, run, comparison)
                comparison["peak_delta_bytes"] = delta
                if args.require_59_memory and (not delta or any(v > 0 for v in delta.values())):
                    failed = True
                memory |= bool(delta and all(v <= 0 for v in delta.values()))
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
        direct |= comparison.get("direct", False) and comparison["count"] == 70
        target |= meets_target(comparison)
        if comparison.get("direct"):
            comparison["meets_56_target"] = meets_56_target(comparison)
            target56 |= comparison["meets_56_target"]
            if comparison["fused_prefill"]:
                comparison["meets_57_target"] = meets_57_target(comparison)
                target57 |= comparison["meets_57_target"]
        print(path.name, json.dumps(comparison))
        failed |= bool(comparison["changed_mlx_outputs"])
    if args.require_59_memory and not memory:
        parser.error("No matched 70-case split run preserved outputs and all measured memory peaks")
    if args.require_57_target and not target57:
        parser.error("No exact 70-case run reached 85 tok/s below 16 GiB with faster first tokens and generation, continuous sampling and zero swap growth")
    if args.require_56_target and not target56:
        parser.error("No matching 70-case direct run reached 80 tok/s below 16 GiB MLX with continuous sampling and zero swap growth")
    if args.require_direct and not direct:
        parser.error("No 70-case fused Metal report")
    if args.require_55_target and not target:
        parser.error("No matching 70-case Metal run reached 70 tok/s below 17.5 GiB")
    if args.require_residency and not residency:
        parser.error("No demand-loaded expert rows observed")
    if args.require_adaptive and not adaptive:
        parser.error("No active adaptive schedule observed")
    if args.require_packed and not found:
        parser.error("No packed Axiom report found")
    raise SystemExit(int(failed))
