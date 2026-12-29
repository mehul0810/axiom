"""Additional work must fit inside the pinned model's existing working set."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
import sys

from .scheduling import policy

compact_staging = ContextVar('compact_staging', default=False)
MIB = 1 << 20
# Matched 5.8 M1 Max packet. Reserve room for a single hybrid fork and
# auxiliary scorer, independently of macOS's larger device recommendation.
PEAK_LIMIT = 16_358_677_654
DRAFT_RESERVE = 192 * MIB


def allow_context(mode, plan):
    # This helper exits before loading any weights. Old, stable swap is
    # permissible here. Pressure, heat, missing readings or eco always veto.
    return (sys.platform == "darwin" and mode in ("semantic", "ane")
            and plan.signals_known and not plan.blocked
            and plan.reason in ("", "high swap use"))


def draft_headroom(mx):
    try:
        active = mx.get_active_memory()
        available = min(PEAK_LIMIT, mx.get_memory_limit())
        return 0 < active and active + mx.get_cache_memory() + DRAFT_RESERVE <= available
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False


def allow_draft(mx, model, step):
    return (os.getenv("AXIOM_SPECULATION") == "ane" and policy.get() == (7, True)
            and getattr(model, "axiom_mapped_layers", 0) == 8
            and type(step) is int and step > 128 and draft_headroom(mx))


@contextmanager
def scratch_budget(mx):
    """Bound idle MLX buffers for one exclusive scheduled generation."""
    limit = (64 if policy.get()[0] == 8 or os.getenv("AXIOM_SPECULATION") == "ane" else 128) * MIB
    # Compact wide prefill when a full 432 MiB bank plus live intermediates
    # would exhaust the matched peak. Decide once for the whole stream.
    compact = mx.get_active_memory() + 640 * MIB > PEAK_LIMIT
    old = mx.set_cache_limit(limit)
    token = compact_staging.set(compact)
    try:
        if old < limit:
            mx.set_cache_limit(old)
        yield
    finally:
        compact_staging.reset(token)
        mx.set_cache_limit(old)
