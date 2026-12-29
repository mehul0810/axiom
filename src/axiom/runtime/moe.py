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


def prepare(model):
    """Pack existing affine rows once, without dequantizing or writing weights."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.activations import swiglu
    from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort

    layers = model.model.layers
    if model.model_type != "qwen3_5_moe" or len(layers) != 40:
        raise ValueError("Expected the verified 40-layer Qwen3.5 MoE model.")

    class Pair(nn.Module):
        def __init__(self, mlp):
            super().__init__()
            self.pair = mlp.gate_proj
            self.down = mlp.down_proj
            for key in ("weight", "scales", "biases"):
                self.pair[key] = mx.concatenate([self.pair[key], mlp.up_proj[key]], axis=-2)
            mx.eval(self.pair.parameters())

    class ExpertPair(Pair):
        def __call__(self, x, indices):
            # Preserve MLX-LM 0.32.2's expert ordering and inverse permutation.
            shape = indices.shape
            x = mx.expand_dims(x, (-2, -3))
            ordered = indices.size >= 64
            if ordered:
                x, indices, inverse = _gather_sort(x, indices)
            both = self.pair(x, indices, sorted_indices=ordered)
            gate, up = mx.split(both, 2, axis=-1)
            y = self.down(swiglu(gate, up), indices, sorted_indices=ordered)
            if ordered:
                y = _scatter_unsort(y, inverse, shape)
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

    class Boundary(nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer
            self.is_linear = layer.is_linear

        def __call__(self, x, mask=None, cache=None):
            output = self.layer(x, mask=mask, cache=cache)
            # Short prompts already fit below the peak. Only synchronize
            # larger prefill blocks, never individual decode tokens.
            if x.shape[1] >= 96:
                mx.eval(output)
            return output

    for i, layer in enumerate(layers):
        layer.mlp.shared_expert = SharedPair(layer.mlp.shared_expert)
        layer.mlp.switch_mlp = ExpertPair(layer.mlp.switch_mlp)
        if (i + 1) % 4 == 0 and i + 1 < len(layers):
            layers[i] = Boundary(layer)
        # Materialize and release one layer at a time during lazy loading.
        mx.eval(layer.parameters())
        mx.clear_cache()
