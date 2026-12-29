"""Session-local selection among installed Qwen3.5 chat snapshots."""

from .hardware import unified_memory_gb
from .moe import chat_options

_TIERS = ("qwen35-4b", "qwen35-9b", "qwen35-35b-a3b")
_REPOS = {"qwen35-4b": "mlx-community/Qwen3.5-4B-4bit",
          "qwen35-9b": "mlx-community/Qwen3.5-9B-4bit"}
_TARGET = {"short": 0, "structured": 1, "complex": 2}


def adaptive_device(requested):
    """Never override a device pin. Probe MLX before importing MLX-LM."""
    if requested:
        return requested
    import mlx.core as mx
    return "gpu" if mx.metal.is_available() else "cpu"


def _candidate(row):
    if not row["installed"] or "chat" not in row["capabilities"] or not row.get("revision"):
        return False
    key = row["key"]
    if key == _TIERS[2]:
        return bool(chat_options(row))
    return key in _REPOS and row["repo"] == _REPOS[key]


class AdaptiveRouter:
    """Freeze the candidate identities, never prompts or model weights."""

    def __init__(self, catalog, device):
        self.device = device
        self.memory = unified_memory_gb()
        self.candidates = {m["key"]: (m["repo"], m["revision"]) for m in catalog if _candidate(m)}
        if not self.candidates:
            raise ValueError("No supported Qwen3.5 chat snapshot installed. Check ./axiom models list.")
        self.recovery = False

    def verify_identity(self, key, spec):
        # The caller verifies files through resolve_model_path and guarded_loader.
        if self.candidates.get(key) != (spec.get("repo"), spec.get("revision")):
            raise ValueError("The adaptive model changed. Restart chat to verify the new installation.")

    def _limit(self, plan):
        # Apply the same cooldown when pressure arrives during verification
        # or while waiting for the slot as when we first evaluate the turn.
        if plan.blocked or plan.reason or not plan.signals_known:
            self.recovery = True
        plan.check()
        if plan.reason or not plan.signals_known or not self.memory:
            return 0, plan.reason or "incomplete hardware readings"
        if self.device == "cpu":
            return 0, "CPU device"
        # Conservative hardware tiers. The snapshot's exact capacity check
        # still runs at resolution, including cache and temporary allocations.
        if self.memory < 16:
            return 0, "under 16 GiB unified memory"
        if self.memory < 32:
            return 1, "under 32 GiB unified memory"
        return 2, ""

    def check_load(self, key, plan):
        # Verification and waiting for the model slot can take several seconds.
        limit, reason = self._limit(plan)
        if key not in self.candidates or key not in _TIERS[:limit + 1]:
            raise ValueError(f"Cannot load {key} under current limits ({reason}). Retry when resources recover.")

    def select(self, workload, plan, *, loaded=None, origin=None):
        limit, reason = self._limit(plan)
        if origin is not None:
            if origin not in self.candidates:
                raise ValueError("The original model is outside adaptive routing. Use /model KEY to pin it.")
            if origin != loaded:
                self.check_load(origin, plan)
            return origin, "original model for continuation or tool feedback"

        # Require two healthy requests before a pressure-driven downgrade
        # can be reversed. Otherwise a single good sample can cause thrashing.
        if self.recovery and plan.signals_known and not plan.reason:
            self.recovery = False
            limit, reason = 0, "waiting for stable readings"
        allowed = [key for key in _TIERS[:limit + 1] if key in self.candidates]
        if not allowed:
            raise ValueError(f"No installed adaptive model fits ({reason}). Free resources or pin a model with /model KEY.")
        target = _TARGET[workload]
        eligible = [key for key in allowed if _TIERS.index(key) <= target]
        key = eligible[-1] if eligible else allowed[0]
        if loaded in allowed and _TIERS.index(loaded) > _TIERS.index(key):
            return loaded, "reuse loaded model"
        if _TIERS.index(key) != target:
            return key, f"{workload} request, {reason if target > limit else 'available installation'}"
        return key, f"{workload} request"
