"""Local, opt-in Axiom LoRA runs. Only the frozen recipe can be loaded."""

import hashlib
import io
import os
import stat

from axiom_models import LOCAL, read_object, validate_key

BASES = {"reasoning": "qwen35-4b", "javascript": "qwen3-4b", "blender": "qwen3-4b"}
STORAGE = LOCAL / "adapters"
WEIGHTS = "adapters.safetensors"


def recipe(domain):
    # Last full attention block on the hybrid model avoids backpropagating
    # through recurrent blocks. Both bases stay in their original 4-bit form.
    return {
        "fine_tune_type": "lora",
        "num_layers": 1 if domain == "reasoning" else 6,
        "lora_parameters": {
            "keys": ["self_attn.q_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.down_proj"],
            "rank": 8, "scale": 10.0, "dropout": 0.0,
        },
    }


def location(run, domain):
    if domain not in BASES:
        raise ValueError("Unknown adapter domain.")
    path = STORAGE / validate_key(run) / domain
    if path.resolve() != path:
        raise ValueError("Refusing a linked adapter path.")
    return path


def read_weights(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular adapter file.")
    limit = 64 * 1024**2
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError("Expected a regular adapter file up to 64 MiB.")
        data = stream.read(limit + 1)
        if len(data) != info.st_size:
            raise ValueError("The adapter changed while reading.")
        return data


def verified_adapter(run, domain, key, revision, *, profile=None):
    path = location(run, domain)
    record = read_object(path / "training.json")
    config = record.get("config", {})
    if not isinstance(config, dict) or record.get("profile") != profile or config.get("profile") != profile:
        raise ValueError("Adapter requires a different training profile. Use axiom train evaluate.")
    if (key != BASES[domain] or not revision or record.get("base") != key
            or record.get("domain") != domain or record.get("revision") != revision
            or read_object(path / "adapter_config.json") != recipe(domain)):
        raise ValueError(f"Incompatible {domain} adapter for {key}. Check the run and base revision.")
    data = read_weights(path / WEIGHTS)
    digest = hashlib.sha256(data).hexdigest()
    if digest != record.get("weights_sha256"):
        raise ValueError(f"Checksum failed for {domain} adapter.")
    return data, digest


def prepare(model, domain):
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    config = recipe(domain)
    model.freeze()
    linear_to_lora_layers(model, config["num_layers"], config["lora_parameters"])
    params = dict(tree_flatten(model.trainable_parameters()))
    if (len(params) != 2 * len(config["lora_parameters"]["keys"]) * config["num_layers"]
            or any(not k.endswith((".lora_a", ".lora_b")) for k in params)):
        raise ValueError("Unexpected trainable parameters. Check the pinned base and MLX-LM version.")
    return params


def attach(model, domain, weights):
    import mlx.core as mx

    params = prepare(model, domain)
    tensors = mx.load(io.BytesIO(weights), format="safetensors")
    if (set(tensors) != set(params)
            or any(t.shape != params[k].shape or t.dtype != params[k].dtype for k, t in tensors.items())):
        raise ValueError("Adapter tensors do not match the expected layers.")
    if not mx.all(mx.stack([mx.all(mx.isfinite(t)) for t in tensors.values()])).item():
        raise ValueError("Adapter contains non-finite values.")
    model.load_weights(list(tensors.items()), strict=False)
    model.eval()
    mx.eval(model.parameters())
