"""Apple Silicon hardware discovery and adaptive resource budgets (stdlib only)."""

import platform
import re
import shutil
import subprocess
from pathlib import Path


def _sysctl(key):
    try:
        res = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=3, check=False)
        return res.stdout.strip() if res.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _memory_free_percent():
    try:
        res = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=4, check=False)
        if res.returncode != 0:
            return None
        match = re.search(r"System-wide memory free percentage:\s*(\d+)%", res.stdout)
        return int(match.group(1)) if match else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _swap_usage():
    raw = _sysctl("vm.swapusage")
    if not raw:
        return None
    result = {}
    for key, label in (("total", "swap_total_mb"), ("used", "swap_used_mb"), ("free", "swap_free_mb")):
        match = re.search(rf"{key}\s*=\s*([0-9.]+)([KMG])", raw)
        if match:
            val = float(match.group(1))
            unit = match.group(2)
            mb = val / 1024.0 if unit == "K" else (val * 1024.0 if unit == "G" else val)
            result[label] = round(mb, 1)
    return result or None


def probe_hardware(path="."):
    """Inspect CPU/chip, unified memory, live memory free %, and free disk."""
    chip = _sysctl("machdep.cpu.brand_string") or platform.processor() or "unknown"
    mem_bytes_raw = _sysctl("hw.memsize")
    mem_gb = round(int(mem_bytes_raw) / (1024 ** 3), 1) if mem_bytes_raw.isdigit() else None
    cpus_raw = _sysctl("hw.ncpu")
    cpus = int(cpus_raw) if cpus_raw.isdigit() else None
    free_pct = _memory_free_percent()
    usage = shutil.disk_usage(Path(path).resolve())
    free_disk_gb = round(usage.free / (1024 ** 3), 1)
    swap = _swap_usage() or {}
    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "chip": chip,
        "cpus": cpus,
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

    if swap_used >= 2048:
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
    return (
        f"Hardware: {hw['chip']} ({hw['os']} {hw['arch']}, {hw['cpus']} CPUs)\n"
        f"Memory:   {mem_str} total, {free_str} free\n"
        f"Disk:     {hw['disk_free_gb']} GiB free\n"
        f"Swap:     {hw['swap_used_mb']} / {hw['swap_total_mb']} MiB used\n"
        f"Budget:   model={rec['recommended_model']}, profile={rec['recommended_profile']}"
    )


if __name__ == "__main__":
    print(format_doctor_report())
