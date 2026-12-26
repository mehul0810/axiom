"""Strict MLX loaders for the independent generator and frozen 2.0 decoder."""
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType, ModuleType

from model.nano11.sources import digest


def _stamp(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def language(weights: Path, sha256: str, *, compact=True):
    """Precast only the matrices the decoder already reads at FP16 precision."""
    stamp = _stamp(weights)
    if digest(weights) != sha256 or _stamp(weights) != stamp:
        raise ValueError("Unexpected Nano generator weights")

    import mlx.core as mx
    from mlx.utils import tree_flatten
    from model.nano.model import Decoder

    net = Decoder("fp16")
    net.load_weights(str(weights), strict=True)
    params = tree_flatten(net.parameters())
    if net.count() != 65_389_057 or any(v.ndim != 2 and v.dtype != mx.float32 for _, v in params):
        raise ValueError("Unexpected Nano generator parameters")
    if compact:
        net.load_weights([(k, v.astype(mx.float16) if v.ndim == 2 else v)
                          for k, v in params], strict=True)
    del params
    net.eval()
    mx.eval(net.parameters())
    if digest(weights) != sha256 or _stamp(weights) != stamp:
        raise ValueError("Nano generator changed while loading")
    return net


def _legacy_runtime(hash_file):
    """Bind only the frozen load and verification functions to private globals.

    Older modules import digest by value and call one another recursively.
    Preserve the original classes and function bodies without touching any
    imported module or sharing a cache with another thread or load.
    """
    from model.nano20 import runtime

    modules = {}

    def bind(module):
        if module in modules:
            return modules[module]
        local = modules[module] = ModuleType(module.__name__)
        scope = vars(local)
        scope.update(vars(module))
        scope["digest"] = hash_file
        for key, value in vars(module).items():
            if (isinstance(value, ModuleType) and value.__name__.startswith("model.nano")
                    and value.__name__.endswith((".runtime", ".guard"))):
                scope[key] = bind(value)
            elif key in ("load", "verify", "files", "identity") and isinstance(value, FunctionType):
                fn = FunctionType(value.__code__, scope, key, value.__defaults__, value.__closure__)
                fn.__kwdefaults__ = value.__kwdefaults__
                scope[key] = fn
        return local

    return bind(runtime)


@contextmanager
def _snapshot():
    """Hash once per path in one pass. Reject even transient file replacements."""
    seen = {}

    def hash_file(path):
        stamp = _stamp(path)
        if path not in seen:
            seen[path] = stamp, digest(path)
            if _stamp(path) != stamp:
                raise ValueError(f"Nano dependency changed while hashing: {path}")
        original, value = seen[path]
        if original != stamp:
            raise ValueError(f"Nano dependency changed while loading: {path}")
        return value

    legacy = _legacy_runtime(hash_file)
    try:
        hash_file(legacy.PIN)
        yield legacy, legacy.verify()
        for path, (stamp, _) in seen.items():
            if _stamp(path) != stamp:
                raise ValueError(f"Nano dependency changed while loading: {path}")
    finally:
        seen.clear()


def verify_previous():
    """Return the complete 2.0 candidate after one independent verification."""
    with _snapshot() as (_, pin):
        return pin


def previous():
    """Load unchanged 2.0 modules between two independent full digest passes."""
    with _snapshot() as (legacy, pin):
        import mlx.core as mx
        net = legacy.load()
        # The 1.7 bridge is the one head the older loaders leave lazy.
        mx.eval(net.previous.previous.parent.actions.head.parameters())
        if verify_previous() != pin:
            raise ValueError("Nano 2.0 changed while loading")
        return net
