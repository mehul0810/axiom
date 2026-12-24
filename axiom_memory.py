"""Shared capacity estimates. Live pressure and thermal checks stay in axiom_resources."""

from dataclasses import dataclass

GIB = 1024 ** 3
DEFAULT_PIXELS = 512 * 512
MIN_PIXELS = 256 * 256
FALLBACK_KV = 256 * 1024


def kv_bytes_per_token(config):
    """Estimate FP16 keys and values. Count every layer even for hybrid models."""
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
    return 4 * layers * kv_heads * width if layers and kv_heads and width else FALLBACK_KV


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

    def describe(self):
        assumption = " (assuming 16 GiB)" if self.assumed else ""
        return f"{self.required / GIB:.2f} GiB of a {self.budget_gib:g} GiB budget{assumption}"


def plan_model(size, kind, *, context=8192, kv_bytes=None, pixels=DEFAULT_PIXELS):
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
        for ceiling in dict.fromkeys((context, 8192, 4096)):
            if ceiling > context:
                continue
            required = size + extra * GIB + ceiling * (kv_bytes or FALLBACK_KV)
            if required <= limit:
                return Capacity(required, budget, ceiling, not capacity)
        advice = "Choose a smaller or more heavily quantized model."
    assumption = " (assuming 16 GiB)" if not capacity else ""
    raise ValueError(f"Estimated {kind} working set {required/GIB:.2f} GiB exceeds the "
                     f"{budget:g} GiB budget{assumption}. {advice}")
