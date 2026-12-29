"""Shared capacity estimates. Live pressure and thermal checks stay in axiom_resources."""

from dataclasses import dataclass

GIB = 1024 ** 3
DEFAULT_PIXELS = 512 * 512
MIN_PIXELS = 256 * 256
FALLBACK_KV = 256 * 1024


@dataclass(frozen=True)
class CacheBudget:
    """One sequence with full-attention KV and optional recurrent state."""
    per_token: int
    fixed: int = 0
    full_layers: int = 0
    linear_layers: int = 0

    def bytes_for(self, tokens, kind):
        # MLX-LM KVCache allocates in blocks of 256. Axiom chat can hold the
        # committed prompt and the mutable decoder branch at the same time.
        padded = (tokens + 255) // 256 * 256
        copies = 2 if kind == "text" and self.full_layers else 1
        return copies * (self.fixed + padded * self.per_token)


def cache_budget(config):
    """Match MLX-LM's Qwen3.5 dense and MoE layer layout, with a generic fallback."""
    text = config.get("text_config", config)
    if not isinstance(text, dict):
        raise ValueError("Invalid text model configuration.")

    def dimension(key, default=None):
        value = text.get(key)
        if value is None:
            return default
        if type(value) is not int or not 1 <= value <= 2**20:
            raise ValueError(f"Invalid model dimension: {key}.")
        return value

    layers = dimension("num_hidden_layers")
    heads = dimension("num_attention_heads")
    kv_heads = dimension("num_key_value_heads", heads)
    width = dimension("head_dim")
    hidden = dimension("hidden_size")
    if not width and hidden and heads:
        width = (hidden + heads - 1) // heads
    if not (layers and kv_heads and width):
        return CacheBudget(FALLBACK_KV)
    # Half precision keys and values, unless the configuration requests FP32.
    scalar = 4 if text.get("dtype", text.get("torch_dtype")) == "float32" else 2
    per_layer = 2 * scalar * kv_heads * width
    dense = CacheBudget(per_layer * layers, full_layers=layers)
    if config.get("model_type") not in ("qwen3_5", "qwen3_5_moe"):
        return dense

    interval = dimension("full_attention_interval")
    if interval is None:
        return dense
    if interval > layers:
        raise ValueError("Invalid full_attention_interval for this layer count.")
    layout = text.get("layer_types")
    if layout is not None and (
        not isinstance(layout, list) or len(layout) != layers or any(
            name != ("full_attention" if n % interval == 0 else "linear_attention")
            for n, name in enumerate(layout, 1)
        )
    ):
        raise ValueError("layer_types disagrees with full_attention_interval.")
    full = layers // interval
    if full == layers:
        return dense
    kh = dimension("linear_num_key_heads")
    vh = dimension("linear_num_value_heads")
    kd = dimension("linear_key_head_dim")
    vd = dimension("linear_value_head_dim")
    kernel = dimension("linear_conv_kernel_dim")
    if kernel == 1:
        # MLX-LM slices from -(kernel - 1), retaining the whole input at zero.
        raise ValueError("Hybrid convolution kernels require at least two positions.")
    if not all((kh, vh, kd, vd, kernel)):
        return dense
    if vh % kh:
        raise ValueError("Incompatible linear key and value head counts.")
    # GatedDeltaNet retains the last kernel - 1 projected inputs, plus an
    # FP32 recurrent matrix per value head. MoE routing does not shrink weights.
    conv = scalar * (kernel - 1) * (2 * kh * kd + vh * vd)
    matrix = 4 * vh * vd * kd
    linear = layers - full
    return CacheBudget(per_layer * full, (conv + matrix) * linear, full, linear)


def kv_bytes_per_token(config):
    """Variable KV component only. Use cache_budget for capacity checks."""
    return cache_budget(config).per_token


def image_estimate(size, pixels=DEFAULT_PIXELS):
    return size + 3 * GIB + pixels * 4096


def image_dimensions(width, height):
    dims = tuple(n if n is not None else 512 for n in (width, height))
    if any(type(n) is not int or not 256 <= n <= 1024 or n % 16 for n in dims):
        raise ValueError("Width and height must be multiples of 16 from 256 to 1024.")
    return dims


@dataclass(frozen=True)
class Capacity:
    required: int
    budget_gib: float
    context: int | None = None
    assumed: bool = False
    cache_bytes: int = 0

    def describe(self):
        assumption = " (assuming 16 GiB)" if self.assumed else ""
        return f"{self.required / GIB:.2f} GiB of a {self.budget_gib:g} GiB budget{assumption}"


def plan_model(size, kind, *, context=8192, kv_bytes=None, cache=None, pixels=DEFAULT_PIXELS):
    """Choose a feasible context tier, leaving headroom for macOS and other apps."""
    from axiom_resources import model_budget_gib, unified_memory_gb

    capacity = unified_memory_gb()
    budget = model_budget_gib(capacity)
    limit = budget * GIB
    if kind == "image":
        required = image_estimate(size, pixels)
        if required <= limit:
            return Capacity(required, budget, assumed=not capacity)
        advice = "Choose smaller weights."
        if pixels > MIN_PIXELS and image_estimate(size, MIN_PIXELS) <= limit:
            advice = "Try --width 256 --height 256 for both download and generation."
    else:
        # Model files approximate the resident weights. Allow additional space
        # for MLX and temporary buffers, plus the vision encoder or LoRA work.
        extra = {"text": 2, "vision": 3, "training": 4}[kind]
        cache = cache or CacheBudget(kv_bytes or FALLBACK_KV)
        for ceiling in dict.fromkeys((context, 8192, 4096)):
            if ceiling > context:
                continue
            cache_bytes = cache.bytes_for(ceiling, kind)
            required = size + extra * GIB + cache_bytes
            if required <= limit:
                return Capacity(required, budget, ceiling, not capacity, cache_bytes)
        advice = "Choose a smaller or more heavily quantized model."
    assumption = " (assuming 16 GiB)" if not capacity else ""
    raise ValueError(f"Estimated {kind} working set {required/GIB:.2f} GiB exceeds the "
                     f"{budget:g} GiB budget{assumption}. {advice}")
