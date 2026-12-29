"""Per-turn CPU scheduling hints and load-time residency for adaptive 35B."""
import ctypes
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import sys

# qos_class_t from the Darwin SDK. macOS owns physical core placement.
UTILITY = 0x11
USER_INITIATED = 0x19
# Without a current resource reading, avoid boosting or expanding residency.
policy = ContextVar("axiom_schedule", default=(8, False))


def choose_policy(free, swap, growth, reason, blocked):
    known = free is not None and swap is not None
    constrained = not known or free < 30 or swap >= 2048 or growth >= 128
    interactive = known and not blocked and reason in ("", "high swap use")
    return (8 if constrained else 7), interactive


@lru_cache(maxsize=1)
def _darwin():
    if sys.platform != "darwin":
        return None
    lib = ctypes.CDLL(None)
    try:
        for name, params, result in (
            ("pthread_self", [], ctypes.c_void_p),
            ("pthread_set_qos_class_self_np", [ctypes.c_uint, ctypes.c_int], ctypes.c_int),
            ("pthread_override_qos_class_start_np", [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int], ctypes.c_void_p),
            ("pthread_override_qos_class_end_np", [ctypes.c_void_p], ctypes.c_int),
        ):
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = params, result
    except AttributeError:
        return None
    return lib


def utility_worker():
    """Only call on a dedicated short-lived setup thread."""
    lib = _darwin()
    return bool(lib and lib.pthread_set_qos_class_self_np(UTILITY, 0) == 0)


@contextmanager
def request_priority():
    lib = _darwin() if policy.get()[1] else None
    token = lib and lib.pthread_override_qos_class_start_np(lib.pthread_self(), USER_INITIATED, 0)
    try:
        yield bool(token)
    finally:
        if token:
            lib.pthread_override_qos_class_end_np(token)
