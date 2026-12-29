"""Demand-load routed 4-bit rows from the pinned final shard, without requantization."""
import json
import math
import mmap
import os
import weakref
from pathlib import Path

FIRST_LAYER = 36
SHARD = "model-00004-of-00004.safetensors"


def routes(ids):
    """Monotone remapping preserves the sorted gather kernel and duplicates."""
    selected = sorted(set(ids))
    if not selected or selected[0] < 0 or selected[-1] >= 256:
        raise ValueError("Unexpected 35B expert index")
    slots = {expert: slot for slot, expert in enumerate(selected)}
    return selected, [slots[i] for i in ids]


def tensor_offset(entry, shape, dtype, size):
    start, end = entry["data_offsets"]
    width = 4 if dtype == "U32" else 2
    if (entry["dtype"] != dtype or entry["shape"] != list(shape)
            or not 0 <= start < end <= size or end - start != math.prod(shape) * width):
        raise ValueError("Incompatible 35B expert tensor")
    return start


def identity(file):
    st = os.fstat(file.fileno())
    return st.st_size, st.st_mtime_ns, st.st_ctime_ns


class ExpertStore:
    """One read-only mapping. macOS can reclaim clean pages without swap."""

    def __init__(self, folder, *, metal=False, adaptive=False):
        self.path = Path(folder) / SHARD
        self.file = self.path.open("rb")
        weakref.finalize(self, self.file.close)
        self.initial = identity(self.file)
        length = int.from_bytes(self.file.read(8), "little")
        if not 0 < length <= 16 << 20:
            raise ValueError("Unexpected shard header")
        self.header = json.loads(self.file.read(length))
        self.start = self.file.tell()
        self.adaptive = adaptive
        self.first_layer = FIRST_LAYER
        if adaptive:
            from .scheduling import policy
            # Leave the extra bank file-backed for a speculative cache fork.
            self.first_layer = 40 - (8 if os.getenv("AXIOM_SPECULATION") == "ane" else policy.get()[0])
        self.metal = metal
        self.mapped_bytes = 0
        self.mapping = None if metal else mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)

    def arrays(self, layer, projection):
        import numpy as np
        prefix = f"language_model.model.layers.{layer}.mlp.switch_mlp.{projection}_proj."
        rows, cols = (2048, 512) if projection == "down" else (512, 2048)
        arrays = []
        for field in ("weight", "scales", "biases"):
            weight = field == "weight"
            shape = (256, rows, cols // (8 if weight else 64))
            start = tensor_offset(self.header[prefix + field], shape, "U32" if weight else "BF16",
                                  self.initial[0] - self.start)
            if self.metal:
                arrays.append(self.start + start)
            else:
                arrays.append(np.ndarray(shape, dtype="<u4" if weight else "<u2",
                                         buffer=self.mapping, offset=self.start + start))
        return arrays

    def layer(self, layer, counters):
        if not os.path.samestat(self.path.lstat(), os.fstat(self.file.fileno())) or identity(self.file) != self.initial:
            raise ValueError("Expert shard changed during load")
        import mlx.core as mx
        import numpy as np
        gate, up, down = [self.arrays(layer, name) for name in ("gate", "up", "down")]

        if self.metal:
            from .metal_rows import metal_layer
            return metal_layer(self, gate + up + down, counters)

        def select(indices, ordered):
            # Keep the full bank dimension for MLX sorted prefill kernels.
            # Reducing it can change rounding even with identical expert IDs.
            if ordered:
                selected, slots = range(256), indices
            else:
                selected, mapped = routes(indices.flatten().tolist())
                slots = mx.array(mapped, dtype=indices.dtype).reshape(indices.shape)
            if identity(self.file) != self.initial:
                raise ValueError("Expert shard changed during inference")
            counters["expert_calls"] += 1
            counters["expert_rows"] += len(selected)
            take = slice(None) if ordered else np.asarray(selected, dtype=np.intp)

            def packed(a, b):
                # Write into one buffer. Advanced indexing both complete
                # banks before concatenation doubles host peak on prefill.
                rows, cols = a.shape[1:]
                out = np.empty((len(selected), 2 * rows, cols), dtype=a.dtype)
                for slot, expert in enumerate(selected):
                    out[slot, :rows] = a[expert]
                    out[slot, rows:] = b[expert]
                return mx.array(out)

            def project(x, pair):
                if pair and ordered:
                    tensors = (mx.concatenate([mx.array(a), mx.array(b)], axis=1) for a, b in zip(gate, up))
                elif pair:
                    tensors = (packed(a, b) for a, b in zip(gate, up))
                else:
                    tensors = (mx.array(a[take]) for a in down)
                weight, scales, biases = tensors
                return mx.gather_qmm(x, weight, scales.view(mx.bfloat16), biases.view(mx.bfloat16),
                                     rhs_indices=slots, transpose=True, group_size=64, bits=4,
                                     mode="affine", sorted_indices=ordered)

            return project

        return select
