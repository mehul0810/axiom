"""Inference-only scheduling for the tested Qwen3.5 35B-A3B snapshot."""
from importlib.metadata import version

REVISION = "1e20fd8d42056f870933bf98ca6211024744f7ec"


def chat_options(spec):
    """Only verified chat loaders opt in. Training and other roles stay native."""
    if (spec.get("repo") == "mlx-community/Qwen3.5-35B-A3B-4bit"
            and spec.get("revision") == REVISION):
        return {"inference_revision": REVISION}
    return {}


def supported(revision, device, mx):
    return (revision == REVISION and device == "gpu"
            and version("mlx") == "0.33.0" and version("mlx-lm") == "0.32.2"
            and mx.device_info().get("device_name") == "Apple M1 Max")


def cache_step(offset, incoming):
    """Grow to a native 256-token page without overallocating the first page."""
    end = offset + incoming
    page = 64 if end <= 64 else 128 if end <= 128 else 256
    return ((end + page - 1) // page) * page - offset


def tight_prefill(active, budget):
    # Reserve 512 MiB for temporary buffers before the planner's 75% mark.
    return budget <= 0 or active <= 0 or (active + (512 << 20)) * 4 >= budget * 3


def prepare(model, *, store=None):
    """Pack existing affine rows once, without dequantizing or writing weights."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.activations import swiglu
    from mlx_lm.models.cache import KVCache, ArraysCache
    from .metal_rows import compact_prefill, direct_prefill
    from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort

    layers = model.model.layers
    if model.model_type != "qwen3_5_moe" or len(layers) != 40:
        raise ValueError("Expected the verified 40-layer Qwen3.5 MoE model.")

    class Pair(nn.Module):
        def __init__(self, mlp, *, coalesce=False):
            super().__init__()
            self.pair = mlp.gate_proj
            self.down = mlp.down_proj
            for key in ("weight", "scales", "biases"):
                pair = mx.concatenate([self.pair[key], mlp.up_proj[key]], axis=-2)
                if coalesce:
                    # Keep all three resident projections in one allocation.
                    # Both contiguous views retain the original affine layouts.
                    # Release the reader's down buffer with this layer instead
                    # of keeping every CPU-filled buffer until first inference.
                    down = self.down[key]
                    flat = mx.concatenate([pair.reshape(-1), down.reshape(-1)])
                    left, right = mx.split(flat, [pair.size])
                    pair, self.down[key] = left.reshape(pair.shape), right.reshape(down.shape)
                    # Retire the packed temporary before staging scales/biases.
                    if key == "weight":
                        mx.eval(pair, self.down[key])
                self.pair[key] = pair
            mx.eval(self.pair.parameters())

    class ExpertPair(Pair):
        def __init__(self, mlp, select=None):
            if select is None:
                super().__init__(mlp, coalesce=bool(store and store.adaptive))
            else:
                nn.Module.__init__(self)
            self.select = select

        def __call__(self, x, indices):
            # Preserve MLX-LM 0.32.2's expert ordering and inverse permutation.
            shape = indices.shape
            x = mx.expand_dims(x, (-2, -3))
            ordered = indices.size >= 64
            if ordered:
                x, indices, inverse = _gather_sort(x, indices)
            project = self.select(indices, ordered) if self.select else None
            both = project(x, True) if project else self.pair(x, indices, sorted_indices=ordered)
            gate, up = mx.split(both, 2, axis=-1)
            hidden = swiglu(gate, up)
            y = project(hidden, False) if project else self.down(hidden, indices, sorted_indices=ordered)
            if ordered:
                y = _scatter_unsort(y, inverse, shape)
            if project and ordered and not (store.adaptive and (
                    direct_prefill(indices.size) or compact_prefill(indices.size))):
                # Only the full-bank path needs an explicit barrier. Compact
                # selection reads back the next layer's dependent routes.
                mx.eval(y)
            return y.squeeze(-2)

    class SharedPair(Pair):
        def __call__(self, x):
            if x.shape[1] == 1:
                gate, up = mx.split(self.pair(x), 2, axis=-1)
            else:
                # Wider matrix-matrix projections can change prefill rounding.
                def project(start):
                    p = self.pair
                    span = slice(start, start + width)
                    return mx.quantized_matmul(x, p.weight[span], p.scales[span], p.biases[span],
                                               group_size=p.group_size, bits=p.bits, mode=p.mode,
                                               transpose=True)

                width = self.pair.weight.shape[0] // 2
                gate, up = project(0), project(width)
            return self.down(swiglu(gate, up))

    counters = dict(tight_blocks=0, sync_blocks=0, short_pages=0, medium_pages=0)

    class AdaptiveKV(KVCache):
        def update_and_fetch(self, keys, values):
            incoming = keys.shape[2]
            if self.keys is None or self.offset + incoming > self.keys.shape[2]:
                # Stock growth assumes a fixed step when deciding whether
                # to discard padding. Remove it before changing that step.
                if self.keys is not None and self.offset < self.keys.shape[2]:
                    self.keys, self.values = self.keys_and_values()
                self.step = cache_step(self.offset, incoming)
                if self.offset + self.step == 64:
                    counters["short_pages"] += 1
                elif self.offset + self.step == 128:
                    counters["medium_pages"] += 1
            return super().update_and_fetch(keys, values)

    # This pinned hybrid uses non-rewindable recurrent state in the other
    # layers. Only change allocation granularity, never trim or quantize KV.
    layout = tuple(layer.is_linear for layer in layers)

    def make_cache():
        return [ArraysCache(size=2) if linear else AdaptiveKV() for linear in layout]

    model.make_cache = make_cache
    model.axiom_stats = counters.copy
    model.axiom_adaptive_context = True
    budget = mx.device_info().get("max_recommended_working_set_size") or 0

    class RecurrentDecode(nn.Module):
        """Compile the resident, single-token recurrent step with explicit state."""

        def __init__(self, layer):
            from copy import copy
            from itertools import accumulate

            super().__init__()
            self.layer = layer
            self.is_linear = True
            attn = layer.linear_attn
            names = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
            projections = [getattr(attn, name) for name in names]
            cuts = list(accumulate(p.weight.shape[0] for p in projections))[:-1]
            packed = copy(projections[0])
            for key in ("weight", "scales", "biases"):
                packed[key] = mx.concatenate([p[key] for p in projections], axis=0)
                # Keep original shapes for prefill as views of the packed weights.
                for p, view in zip(projections, mx.split(packed[key], cuts), strict=True):
                    p[key] = view
            mx.eval(packed.parameters())

            @mx.compile
            def step(x, conv, state):
                cache = ArraysCache(size=2)
                cache[0], cache[1] = conv, state
                norm = layer.input_layernorm(x)
                values = mx.split(packed(norm), cuts, axis=-1)
                # Substitute the projections only while tracing this local view.
                # MLX-LM still owns the gated update and state transition.
                view = copy(attn)
                for name, value in zip(names, values, strict=True):
                    setattr(view, name, lambda _, value=value: value)
                h = x + view(norm, cache=cache)
                out = h + layer.mlp(layer.post_attention_layernorm(h))
                return out, cache[0], cache[1]

            self.step = step

        def __call__(self, x, mask=None, cache=None):
            if (x.shape[:2] == (1, 1) and mask is None and isinstance(cache, ArraysCache)
                    and cache.lengths is None and cache.left_padding is None
                    and cache[0] is not None and cache[1] is not None):
                y, cache[0], cache[1] = self.step(x, cache[0], cache[1])
                counters["recurrent_calls"] += 1
                return y
            return self.layer(x, mask=mask, cache=cache)

    class Boundary(nn.Module):
        def __init__(self, layer, block):
            super().__init__()
            self.layer = layer
            self.is_linear = layer.is_linear
            self.block = block

        def __call__(self, x, mask=None, cache=None):
            output = self.layer(x, mask=mask, cache=cache)
            tokens = x.shape[1]
            if tokens >= 96:
                if self.block % 2:
                    if not tight_prefill(mx.get_active_memory(), budget):
                        return output
                    counters["tight_blocks"] += 1
                counters["sync_blocks"] += 1
                mx.eval(output)
            return output

    if store:
        counters.update(expert_calls=0, expert_rows=0)
    def install(layers, store, prepared):
        for i, layer in enumerate(layers):
            layer.mlp.shared_expert = SharedPair(layer.mlp.shared_expert)
            select = None
            if store and i >= store.first_layer:
                select = prepared.result()[0][i] if prepared else store.layer(i, counters)
            layer.mlp.switch_mlp = ExpertPair(layer.mlp.switch_mlp, select)
            if prepared and not select and layer.is_linear:
                layer = layers[i] = RecurrentDecode(layer)
            if (i + 1) % 2 == 0 and i + 1 < len(layers):
                layers[i] = Boundary(layer, (i + 1) // 2)
            # Materialize and release one layer at a time during lazy loading.
            mx.eval(layer.parameters())
            mx.clear_cache()

    if store and store.adaptive:
        from concurrent.futures import ThreadPoolExecutor
        from .scheduling import utility_worker
        counters.update(priority_requests=0, direct_calls=0, prefill_calls=0, recurrent_calls=0)

        def note_priority(raised):
            counters["priority_requests"] += int(raised)

        def prepare_banks():
            utility = utility_worker()
            banks = {i: store.layer(i, counters) for i in range(store.first_layer, len(layers))}
            return banks, utility

        model.axiom_note_priority = note_priority
        model.axiom_mapped_layers = len(layers) - store.first_layer
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="axiom-map") as worker:
            prepared = worker.submit(prepare_banks)
            install(layers, store, prepared)
            model.axiom_utility_qos = prepared.result()[1]
    else:
        install(layers, store, None)
