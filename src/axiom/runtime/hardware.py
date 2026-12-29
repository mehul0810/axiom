"""Apple Silicon hardware discovery and adaptive resource budgets (stdlib only)."""

import ctypes
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path


def footprint():
    # Darwin sys/resource.h rusage_info_v0 has a UUID and ten uint64s.
    # ri_phys_footprint is the eighth uint64 after the 16-byte UUID.
    buf = (ctypes.c_uint64 * 12)()
    if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 0, ctypes.byref(buf)):
        raise RuntimeError("macOS process footprint unavailable")
    return buf[9]


def _sysctl(key):
    try:
        res = subprocess.run(["/usr/sbin/sysctl", "-n", key], capture_output=True, text=True, timeout=1, check=False)
        return res.stdout.strip() if res.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _memory_free_percent():
    try:
        res = subprocess.run(["/usr/bin/memory_pressure"], capture_output=True, text=True, timeout=1, check=False)
        if res.returncode != 0:
            return None
        match = re.search(r"System-wide memory free percentage:\s*(\d+)%", res.stdout)
        return int(match.group(1)) if match and int(match.group(1)) <= 100 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _swap_usage():
    raw = _sysctl("vm.swapusage")
    if not raw:
        return None
    result = {}
    for key, label in (("total", "swap_total_mb"), ("used", "swap_used_mb"), ("free", "swap_free_mb")):
        match = re.search(rf"{key}\s*=\s*(\d+(?:\.\d+)?)([KMG])", raw)
        if match:
            val = float(match.group(1))
            unit = match.group(2)
            mb = val / 1024.0 if unit == "K" else (val * 1024.0 if unit == "G" else val)
            result[label] = round(mb, 1)
    return result or None


def memory_sample():
    """Read only live pressure indicators, never run system_profiler on a turn."""
    return _memory_free_percent(), (_swap_usage() or {}).get("swap_used_mb")


def memory_warning(free_pct, swap_used, growth=0):
    """A conservative heuristic. The macOS percentage is not a byte budget."""
    if free_pct is not None and free_pct < 20:
        return "low system memory"
    if growth >= 128:
        return "rising swap"
    if swap_used is not None and swap_used >= 2048:
        return "high swap use"
    return ""


def _gpu_cores():
    try:
        res = subprocess.run(
            ["system_profiler", "SPDisplaysDataType"],
            capture_output=True, text=True, timeout=6, check=False,
        )
        if res.returncode != 0:
            return None
        match = re.search(r"Total Number of Cores:\s*(\d+)", res.stdout)
        return int(match.group(1)) if match else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def unified_memory_gb():
    raw = _sysctl("hw.memsize")
    return round(int(raw) / (1024 ** 3), 1) if raw.isdigit() else None


def model_budget_gib(capacity):
    """Reserve 4 GiB for macOS and other apps. Assume 16 GiB if unknown."""
    return max(0, (capacity or 16) - 4)


def probe_hardware(path="."):
    """Inspect CPU/chip, unified memory, live memory free %, and free disk."""
    chip = _sysctl("machdep.cpu.brand_string") or platform.processor() or "unknown"
    mem_gb = unified_memory_gb()
    cpus_raw = _sysctl("hw.ncpu")
    cpus = int(cpus_raw) if cpus_raw.isdigit() else None
    free_pct = _memory_free_percent()
    usage = shutil.disk_usage(Path(path).resolve())
    free_disk_gb = round(usage.free / (1024 ** 3), 1)
    swap = _swap_usage() or {}
    p_raw = _sysctl("hw.perflevel0.physicalcpu")
    e_raw = _sysctl("hw.perflevel1.physicalcpu")
    p_cores = int(p_raw) if p_raw.isdigit() else None
    e_cores = int(e_raw) if e_raw.isdigit() else None
    gpu_cores = _gpu_cores() if platform.system() == "Darwin" and platform.machine() == "arm64" else None
    has_ane = platform.system() == "Darwin" and platform.machine() == "arm64" and chip.startswith("Apple ")
    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "chip": chip,
        "cpus": cpus,
        "perf_cores": p_cores,
        "eff_cores": e_cores,
        "gpu_cores": gpu_cores,
        "neural_engine": has_ane,
        "memory_gb": mem_gb,
        "memory_free_pct": free_pct,
        "disk_free_gb": free_disk_gb,
        "swap_used_mb": swap.get("swap_used_mb"),
        "swap_total_mb": swap.get("swap_total_mb"),
    }


def recommend_budget(info=None):
    """Recommend a safe model tier and context profile from live hardware readings."""
    hw = info if info is not None else probe_hardware()
    mem_gb = hw.get("memory_gb") or 0
    free_pct = hw.get("memory_free_pct")
    disk_gb = hw.get("disk_free_gb") or 0
    swap_used = hw.get("swap_used_mb") or 0

    if memory_warning(free_pct, swap_used):
        profile = "low"
        model_tier = "qwen35-4b"
    elif mem_gb >= 32 and (free_pct is None or free_pct >= 65) and disk_gb >= 15:
        profile = "normal"
        model_tier = "qwen35-9b" if disk_gb >= 20 and (free_pct is None or free_pct >= 70) else "qwen35-4b"
    elif mem_gb >= 16 and (free_pct is None or free_pct >= 45):
        profile = "normal" if (free_pct is None or free_pct >= 60) else "low"
        model_tier = "qwen35-4b"
    else:
        profile = "low"
        model_tier = "qwen35-4b"
    return {
        "recommended_model": model_tier,
        "recommended_profile": profile,
        "hardware": hw,
    }


def format_doctor_report():
    rec = recommend_budget()
    hw = rec["hardware"]
    free_str = f"{hw['memory_free_pct']}%" if hw["memory_free_pct"] is not None else "unknown"
    mem_str = f"{hw['memory_gb']} GiB" if hw["memory_gb"] is not None else "unknown"
    allowance = model_budget_gib(hw["memory_gb"])
    assumption = " (assuming 16 GiB)" if not hw["memory_gb"] else ""
    return (
        f"Hardware: {hw['chip']} ({hw['os']} {hw['arch']}, {hw['cpus'] or '?'} CPUs: {hw['perf_cores'] or '?'}P/{hw['eff_cores'] or '?'}E, {hw['gpu_cores'] or '?'} GPU, ANE={'available' if hw['neural_engine'] else 'unconfirmed'})\n"
        f"Memory:   {mem_str} total, {free_str} free\n"
        f"Models:   {allowance:g} GiB planning budget, 4 GiB reserved{assumption}\n"
        f"Disk:     {hw['disk_free_gb']} GiB free\n"
        f"Swap:     {hw['swap_used_mb'] if hw['swap_used_mb'] is not None else '?'} / {hw['swap_total_mb'] if hw['swap_total_mb'] is not None else '?'} MiB used\n"
        f"Budget:   model={rec['recommended_model']}, profile={rec['recommended_profile']}"
    )


if __name__ == "__main__":
    print(format_doctor_report())
