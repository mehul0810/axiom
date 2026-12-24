"""Apply a local UNet attention LoRA to one disposable SD or SDXL pipeline."""

import re

from axiom_image_lora import layer_alpha, metadata_alpha


_PROJECTION = re.compile(
    r"(?:(?:down|up)_blocks\.\d+|mid_block)\.attentions\.\d+\.transformer_blocks\.\d+\."
    r"attn[12]\.to_(?:q|k|v|out\.0)\.weight"
)
_FLOATS = {"F16", "BF16", "F32"}
_LAYOUTS = ((".lora_A.weight", ".lora_B.weight"), (".lora.down.weight", ".lora.up.weight"),
            (".lora_down.weight", ".lora_up.weight"))


def _pairs(unet, adapter):
    metadata = metadata_alpha(adapter.metadata(), "unet")
    # Build the lookup from actual model parameters. Never resolve attributes
    # or execute a loader selected by an adapter key or metadata field.
    targets = {}
    for name, weight in unet.named_parameters():
        if _PROJECTION.fullmatch(name):
            target = name.removesuffix(".weight")
            targets["unet." + target] = weight
            targets["lora_unet_" + target.replace(".", "_")] = weight

    pending = set(adapter.keys())
    if not 1 <= len(pending) <= 4096:
        raise ValueError("Expected 1 to 4096 UNet attention LoRA tensors.")
    pairs = []
    seen = set()
    for prefix, weight in targets.items():
        for down_suffix, up_suffix in _LAYOUTS:
            down, up = prefix + down_suffix, prefix + up_suffix
            if down not in pending or up not in pending:
                continue
            if id(weight) in seen:
                raise ValueError("Duplicate LoRA weights for the same UNet projection.")
            seen.add(id(weight))
            a, b = adapter.get_slice(down), adapter.get_slice(up)
            rows, columns = weight.shape
            shape = a.get_shape()
            if (a.get_dtype() not in _FLOATS or b.get_dtype() not in _FLOATS
                    or len(shape) != 2 or not 1 <= shape[0] <= 256 or shape[1] != columns
                    or b.get_shape() != [rows, shape[0]]):
                raise ValueError("Expected compatible floating-point UNet LoRA matrices of rank 1 to 256.")
            rank = shape[0]
            tensor_alpha = None
            key = prefix + ".alpha"
            if key in pending:
                view = adapter.get_slice(key)
                if view.get_shape() not in ([], [1]) or view.get_dtype() not in _FLOATS | {"I32", "I64"}:
                    raise ValueError("Expected one numeric alpha per LoRA target.")
                tensor_alpha = adapter.get_tensor(key).item()
                pending.remove(key)
            alpha = layer_alpha(rank, tensor_alpha, metadata)
            pending.difference_update((down, up))
            pairs.append((weight, down, up, alpha / rank))
    if pending:
        raise ValueError("Incomplete or unsupported LoRA. Use UNet attention Q/K/V/output pairs for this model.")
    return pairs


def apply_lora(unet, path, scale):
    """Merge one projection at a time on CPU before moving the fresh pipeline to MPS."""
    from safetensors import safe_open
    import torch

    with safe_open(str(path), framework="pt", device="cpu") as adapter, torch.no_grad():
        for weight, down, up, ratio in _pairs(unet, adapter):
            a, b = adapter.get_tensor(down), adapter.get_tensor(up)
            merged = torch.addmm(weight.float(), b.float(), a.float(), alpha=scale * ratio).to(weight.dtype)
            if not torch.isfinite(merged).all().item():
                raise ValueError("LoRA produced non-finite weights. Check the adapter or lower its scale.")
            weight.copy_(merged)
