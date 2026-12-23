"""Choose a prompt chunk size once per chat turn. Never change system settings."""

from dataclasses import dataclass
import json
import math
import os
import subprocess
import sys


@dataclass(frozen=True)
class Plan:
    max_tokens: int
    prefill_step_size: int
    reason: str
    status: str


# Fixed local Foundation query. No chat content, file paths or shell interpolation.
_PROCESS_INFO = """
ObjC.import("Foundation");
const info = $.NSProcessInfo.processInfo;
JSON.stringify([Number(info.thermalState), info.isLowPowerModeEnabled]);
"""
_THERMAL = ("nominal", "fair", "serious", "critical")


def _power():
    if sys.platform != "darwin":
        return None, None
    try:
        result = subprocess.run(
            ["/usr/bin/osascript", "-l", "JavaScript", "-e", _PROCESS_INFO],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=0.35, check=True,
        )
        thermal, low = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return None, None
    state = _THERMAL[thermal] if type(thermal) is int and 0 <= thermal < 4 else None
    return state, low if type(low) is bool else None


def _load():
    try:
        count = os.cpu_count()
        if type(count) is int and count > 0:
            load = os.getloadavg()[0]
            if type(load) in (float, int) and math.isfinite(load) and load >= 0:
                return load / count
    except (AttributeError, OSError, TypeError, ValueError, IndexError, OverflowError):
        pass
    return None


def _working_set():
    # Only query an already initialized MLX runtime. This is process usage
    # relative to the device recommendation, not system-wide free memory.
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return None
    try:
        budget = mx.device_info()["max_recommended_working_set_size"]
        active = mx.get_active_memory()
        if type(budget) is int and budget > 0 and type(active) is int and active >= 0:
            return active / budget
    except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError, OverflowError):
        pass
    return None


def plan_turn(max_tokens):
    """Use MLX-LM's default 2048 unless a valid reading calls for smaller chunks."""
    thermal, low = _power()
    load = _load()
    usage = _working_set()
    reasons = []
    if thermal in ("serious", "critical"):
        reasons.append(f"{thermal} thermal state")
    if low:
        reasons.append("low power mode")
    if load is not None and load >= 1.15:
        reasons.append("high one-minute load")
    if usage is not None and usage >= 0.75:
        reasons.append("high MLX memory use")

    step = 128 if reasons else 2048
    power = "unknown" if low is None else ("on" if low else "off")
    load_text = "unknown" if load is None else f"{load:.2f}"
    usage_text = "unknown" if usage is None else f"{usage:.1%}"
    status = (
        f"Thermal: {thermal or 'unknown'}, low power: {power}, "
        f"1-minute load per CPU: {load_text}, MLX active / recommended: {usage_text}, "
        f"prefill: {step} tokens"
    )
    return Plan(max_tokens, step, ", ".join(reasons), status)
