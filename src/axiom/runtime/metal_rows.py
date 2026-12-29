"""Native routed gathers for the pinned M1 Max model."""
from functools import lru_cache
import importlib.util
from pathlib import Path

from .residency import identity


@lru_cache(maxsize=1)
def extension():
    path = Path(__file__).resolve().parents[3] / "local/metal/_axiom_gather.so"
    try:
        spec = importlib.util.spec_from_file_location("_axiom_gather", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except (ImportError, OSError) as exc:
        raise RuntimeError("Build the compatible expert extension with sh build_metal.sh") from exc


def metal_layer(store, offsets, counters):
    import mlx.core as mx

    bank = extension().Rows(store.file.fileno(), offsets)
    if store.adaptive and not hasattr(bank, "direct"):
        raise RuntimeError("Rebuild the 5.6 extension with sh build_metal.sh")
    store.mapped_bytes += bank.mapped_bytes
    counters["metal_calls"] = 0

    def select(indices, ordered):
        if identity(store.file) != store.initial:
            raise ValueError("Expert shard changed during inference")
        # Sorted prefill needs all 256 rows to keep MLX's kernel selection.
        # In decode stage one row per route, retaining repeats in order.
        count = 256 if ordered else indices.size
        if store.adaptive and not ordered and count == 8 and tuple(indices.shape) == (1, 1, 8):
            counters["expert_calls"] += 1
            counters["expert_rows"] += count
            counters["metal_calls"] += 1
            counters["direct_calls"] += 1
            ids = indices.astype(mx.uint32)
            return lambda x, pair: bank.direct(ids, x)

        dense = mx.arange(count, dtype=mx.uint32)
        slots = indices if ordered else dense.reshape(indices.shape)
        ids = dense if ordered else indices.astype(mx.uint32)
        if store.adaptive and ordered:
            # Retain the 256-row dimension for identical kernel selection.
            # The sentinel skips reads for experts absent from this block.
            used = mx.zeros((count,), dtype=mx.uint32).at[indices].add(1)
            ids = mx.where(used > 0, dense, mx.array(256, dtype=mx.uint32))
        data = bank.gather(ids)
        # Split the flat U32 workspace into paired and down projection
        # weights, BF16 scales and BF16 biases (two values per word).
        weights, params = 131072, 8192
        pair = 2 * (weights + 2 * params)
        cuts = [count * n for n in (2 * weights, pair - 2 * params, pair,
                                    pair + weights, pair + weights + params)]
        groups = mx.split(data, cuts)
        counters["expert_calls"] += 1
        counters["expert_rows"] += count
        counters["metal_calls"] += 1

        def project(x, pair):
            w, s, b = groups[:3] if pair else groups[3:]
            rows = 1024 if pair else 2048
            return mx.gather_qmm(x, w.reshape(count, rows, -1),
                                 s.view(mx.bfloat16).reshape(count, rows, -1),
                                 b.view(mx.bfloat16).reshape(count, rows, -1),
                                 rhs_indices=slots, transpose=True, group_size=64,
                                 bits=4, mode="affine", sorted_indices=ordered)

        return project

    return select
