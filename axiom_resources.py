"""Shared Apple Silicon planning and cooperative model handoff. No system changes."""

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from axiom.runtime.hardware import memory_sample as _shell_memory_sample
from axiom.runtime.hardware import memory_warning, model_budget_gib, unified_memory_gb
from axiom_profiles import preferred_profile

MODES = ("eco", "balanced", "performance")


def add_power_option(parser):
    parser.add_argument("--power", choices=MODES, default="balanced",
                        help="Resource policy for this run (default: balanced)")


@dataclass(frozen=True)
class Plan:
    max_tokens: int
    prefill_step_size: int
    reason: str
    status: str
    profile: str = "normal"
    blocked: str = ""
    power_known: bool = False
    signals_known: bool = False

    def check(self):
        if self.blocked:
            raise RuntimeError(f"Generation paused: {self.blocked}. Free memory or let the Mac cool and retry.")
        return self


# Fixed local Foundation query. No chat content, file paths or shell interpolation.
_PROCESS_INFO = """
ObjC.import("Foundation");
const info = $.NSProcessInfo.processInfo;
JSON.stringify([Number(info.thermalState), info.isLowPowerModeEnabled]);
"""
_THERMAL = ("nominal", "fair", "serious", "critical")


def _loaded_sensors():
    # Reading resource signals must never initialize MLX or Metal. Older
    # optional extensions fall back to the existing macOS command probes.
    if sys.platform == "darwin" and os.getenv("AXIOM_EXPERT_RESIDENCY") == "adaptive":
        rows = sys.modules.get("axiom.runtime.metal_rows")
        if rows is not None and rows.extension.cache_info().currsize:
            return rows.extension()
    return None


def memory_sample():
    sensors = _loaded_sensors()
    if sensors is not None:
        try:
            free, used = sensors.memory()
            if type(free) is int and 0 <= free <= 100 and type(used) is int and used >= 0:
                return free, round(used / (1 << 20), 1)
        except (AttributeError, RuntimeError, OSError, TypeError, ValueError, OverflowError):
            pass
    return _shell_memory_sample()


def _power():
    if sys.platform != "darwin":
        return None, None
    sensors = _loaded_sensors()
    if sensors is not None:
        try:
            thermal, low = sensors.power()
            if type(thermal) is int and 0 <= thermal < 4 and type(low) is bool:
                return _THERMAL[thermal], low
        except (AttributeError, RuntimeError, OSError, TypeError, ValueError):
            pass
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


def plan_turn(max_tokens, *, mode="balanced", memory=(None, None), growth=0):
    """Keep the requested output budget intact. Bound prompt size and prefill work."""
    if mode not in MODES:
        raise ValueError(f"Unknown power mode: {mode}")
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
    free, swap = memory
    warning = memory_warning(free, swap, growth)
    if warning:
        reasons.append(warning)
    if mode == "eco":
        reasons.append("eco mode")

    step = 128 if reasons else 2048
    profile = "low" if reasons else preferred_profile(mode)
    blocked = "critical thermal state" if thermal == "critical" else ""
    if free is not None and free < 8:
        blocked = "critical memory pressure"
    power = "unknown" if low is None else ("on" if low else "off")
    load_text = "unknown" if load is None else f"{load:.2f}"
    usage_text = "unknown" if usage is None else f"{usage:.1%}"
    status = (
        f"Thermal: {thermal or 'unknown'}, low power: {power}, "
        f"1-minute load per CPU: {load_text}, MLX active / recommended: {usage_text}, "
        f"system free: {str(free) + '%' if free is not None else 'unavailable'}, "
        f"swap: {f'{swap:.0f} MiB' if swap is not None else 'unavailable'}, "
        f"power: {mode}, auto profile: {profile}, prefill: {step} tokens"
    )
    power_known = thermal is not None and low is not None
    signals_known = power_known and load is not None and free is not None and swap is not None
    return Plan(max_tokens, step, ", ".join(reasons), status, profile, blocked, power_known, signals_known)


class Planner:
    """Track recent swap growth within one session, without a sampler thread."""

    def __init__(self, mode="balanced"):
        self.mode = mode
        self.samples = []

    def __call__(self, max_tokens):
        free, swap = memory_sample() if sys.platform == "darwin" else (None, None)
        now = time.monotonic()
        self.samples = [(t, mb) for t, mb in self.samples[-63:] if now - t <= 30]
        growth = 0
        if swap is not None:
            self.samples.append((now, swap))
            growth = swap - min(mb for _, mb in self.samples)
        plan = plan_turn(max_tokens, mode=self.mode, memory=(free, swap), growth=growth)
        if os.getenv("AXIOM_EXPERT_RESIDENCY") == "adaptive":
            from axiom.runtime.scheduling import choose_policy, policy
            policy.set(choose_policy(free, swap, growth, plan.reason, plan.blocked or not plan.signals_known))
        return plan

    def before_load(self):
        plan = self(0)
        if getattr(plan, "blocked", ""):
            plan.check()
        return plan


class ModelSlot:
    """One set of resident weights per installation. Only the owner can unload.

    A waiting CLI holds the request lock until the owner yields or the wait
    expires. Kernel locks disappear on exit, including after interrupted loads.
    """

    def __init__(self, directory=None, timeout=8):
        self.directory = Path(directory) if directory else ROOT / "local"
        self.timeout = timeout
        self.owner = None
        self.next_poll = 0

    def _open(self, name):
        if self.directory.resolve() != self.directory.absolute():
            raise ValueError("Model coordination requires a regular local directory.")
        self.directory.mkdir(exist_ok=True)
        fd = os.open(self.directory / name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            os.close(fd)
            raise ValueError("Expected a private model coordination file.")
        return os.fdopen(fd, "r+b")

    @staticmethod
    def _claim(file, deadline):
        while True:
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise RuntimeError("Another Axiom session is busy. Retry after it finishes or use /unload in that session.") from None
                time.sleep(0.05)

    def acquire(self):
        if self.owner is not None:
            return
        deadline = time.monotonic() + self.timeout
        with self._open("model-request.lock") as request:
            self._claim(request, deadline)
            owner = self._open("model-resident.lock")
            try:
                self._claim(owner, deadline)
                self.owner = owner
                self.next_poll = time.monotonic() + 10
            except BaseException:
                owner.close()
                raise

    def requested(self):
        if self.owner is None:
            return False
        with self._open("model-request.lock") as request:
            try:
                fcntl.flock(request, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False

    def release(self):
        if self.owner is not None:
            self.owner.close()
            self.owner = None

    def idle_reason(self):
        if self.requested():
            return "Another Axiom task needs memory"
        if self.owner is not None and sys.platform == "darwin" and time.monotonic() >= self.next_poll:
            self.next_poll = time.monotonic() + 10
            return memory_warning(*memory_sample())
        return ""


@contextmanager
def model_session(task, mode="balanced", *, planner=None):
    """Short-lived jobs hold the slot through inference, including failed runs."""
    slot = ModelSlot()
    slot.acquire()
    try:
        if planner is None:
            planner = Planner(mode)
        plan = planner.before_load()
        if task in ("image", "vision", "benchmark"):
            print(f"{task}: {plan.status}", file=sys.stderr, flush=True)
        yield plan
    finally:
        slot.release()
