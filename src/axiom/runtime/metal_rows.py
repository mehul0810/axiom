"""Native routed gathers for the pinned M1 Max model."""
from functools import lru_cache
import importlib.util
from pathlib import Path

from .residency import identity, routes
from .scheduling import policy
from .orchestration import compact_staging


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


def direct_prefill(routes):
    # At 4 routes per expert MLX switches from QMV to matrix products.
    # Different accumulation orders change the pinned model's logits.
    return 64 <= routes < 4 * 256 and routes % 8 == 0


def compact_prefill(route_count):
    # The matrix kernel already applies at 4 routes/expert, even for the
    # full bank. Remapping a smaller batch could cross that threshold.
    # Compact only under pressure or an explicit scratch constraint.
    return (4 * 256 <= route_count <= 512 * 8 and route_count % 8 == 0
            and (policy.get() == (8, False) or compact_staging.get()))


def metal_layer(store, offsets, counters):
    import mlx.core as mx

    bank = extension().Rows(store.file.fileno(), offsets)
    if store.adaptive and not hasattr(bank, "projection"):
        raise RuntimeError("Rebuild the extension with sh build_metal.sh")
    store.mapped_bytes += bank.mapped_bytes
    counters["metal_calls"] = 0
    if store.adaptive:
        counters.update(compact_calls=0, staged_rows_saved=0, split_calls=0)

    def select(indices, ordered):
        if identity(store.file) != store.initial:
            raise ValueError("Expert shard changed during inference")
        prefill = store.adaptive and ordered and direct_prefill(indices.size)
        decode = store.adaptive and not ordered and tuple(indices.shape) == (1, 1, 8)
        # A full bank is the upper bound for sorted matrix products.
        count = 256 if ordered and not prefill else indices.size
        counters["expert_calls"] += 1
        counters["expert_rows"] += count
        counters["metal_calls"] += 1
        if prefill or decode:
            counters["prefill_calls" if prefill else "direct_calls"] += 1
            ids = indices.astype(mx.uint32)
            multiply = bank.prefill if prefill else bank.direct
            return lambda x, pair: multiply(ids, x)

        dense = mx.arange(count, dtype=mx.uint32)
        slots = indices if ordered else dense.reshape(indices.shape)
        ids = dense if ordered else indices.astype(mx.uint32)
        if store.adaptive and ordered and compact_prefill(indices.size):
            # Only read the sorted route numbers, never the weights, onto
            # the CPU. The next layer's read also bounds the staged lifetime.
            selected, mapped = routes(indices.tolist())
            ids = mx.array(selected, dtype=mx.uint32)
            slots = mx.array(mapped, dtype=mx.uint32)
            counters["compact_calls"] += 1
            counters["staged_rows_saved"] += count - len(selected)
            counters["expert_rows"] -= count - len(selected)
            count = len(selected)
        elif store.adaptive and ordered:
            # Avoid CPU waits on interactive turns and unusually wide prompts.
            # The sentinel skips reads for experts absent from this block.
            used = mx.zeros((count,), dtype=mx.uint32).at[indices].add(1)
            ids = mx.where(used > 0, dense, mx.array(256, dtype=mx.uint32))
        # Gate/up and down occupy 288 and 144 MiB for a full bank.
        # On wide adaptive blocks, retire the pair before gathering down.
        weights, params = 131072, 8192
        split = store.adaptive and ordered
        if split:
            counters["split_calls"] += 1
        else:
            end = 2 * (weights + 2 * params)
            cuts = [count * n for n in (2 * weights, end - 2 * params, end,
                                        end + weights, end + weights + params)]
            groups = mx.split(bank.gather(ids), cuts)

        def project(x, pair):
            if split:
                if not pair:
                    mx.eval(x)
                width = count * (2 if pair else 1)
                data = bank.projection(ids, pair)
                w, s, b = mx.split(data, [width * weights, width * (weights + params)])
            else:
                w, s, b = groups[:3] if pair else groups[3:]
            rows = 1024 if pair else 2048
            return mx.gather_qmm(x, w.reshape(count, rows, -1),
                                 s.view(mx.bfloat16).reshape(count, rows, -1),
                                 b.view(mx.bfloat16).reshape(count, rows, -1),
                                 rhs_indices=slots, transpose=True, group_size=64,
                                 bits=4, mode="affine", sorted_indices=ordered)

        return project

    return select
