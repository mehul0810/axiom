"""Shared validation for local image LoRA adapters."""

import json
import os
import stat

from axiom_import import source_path

_FLAGS = ("use_dora", "use_rslora", "use_qalora", "fan_in_fan_out", "lora_bias")
_PATTERNS = ("alpha_pattern", "rank_pattern")


def _unique(entries):
    result = dict(entries)
    if len(result) != len(entries):
        raise ValueError("Duplicate LoRA metadata fields.")
    return result


def _peft_config(raw, component):
    """Diffusers serializes PEFT fields as a flat, optionally component-prefixed object."""
    try:
        if not isinstance(raw, str) or len(raw) > 256 * 1024:
            raise ValueError
        config = json.loads(raw, object_pairs_hook=_unique)
        if not isinstance(config, dict) or not config:
            raise ValueError
    except (ValueError, RecursionError) as error:
        raise ValueError("Invalid LoRA adapter metadata.") from error
    if all(key.startswith(component + ".") for key in config):
        config = {key.removeprefix(component + "."): value for key, value in config.items()}
    if any("." in key for key in config):
        raise ValueError(f"Use a LoRA with metadata for {component} only.")
    # Never evaluate adapter-provided patterns or instantiate a PEFT config.
    if (config.get("peft_type", "LORA") != "LORA" or config.get("bias", "none") != "none"
            or any(config.get(key, False) is not False for key in _FLAGS)
            or any(config.get(key, {}) != {} for key in _PATTERNS)
            or any(config.get(key) is not None for key in
                   ("modules_to_save", "alora_invocation_tokens", "layer_replication", "target_parameters"))):
        raise ValueError("Unsupported LoRA metadata. Use plain LoRA without DoRA, rsLoRA, bias or patterns.")
    return config


def _checked_alpha(value):
    if type(value) not in (float, int) or not 0 < value <= 65504:
        raise ValueError("LoRA alpha must be a positive finite FP16-range number.")
    return value


def metadata_alpha(metadata, component):
    """Read a single constant alpha and optional rank. No metadata means per-layer defaults."""
    metadata = metadata or {}
    if any(key.rpartition(".")[2] in (*_FLAGS, *_PATTERNS, "bias", "peft_type") for key in metadata):
        raise ValueError("Use a plain LoRA. PEFT settings must be in lora_adapter_metadata.")
    fields = (("alpha", "rank"), ("lora_alpha", "r"), ("ss_network_alpha", "ss_network_dim"))
    sources = [(a, r) for a, r in fields if a in metadata or r in metadata]
    if "lora_adapter_metadata" in metadata:
        if sources:
            raise ValueError("Conflicting sources for LoRA alpha or rank.")
        config = _peft_config(metadata["lora_adapter_metadata"], component)
        if ("rank" in config and "r" in config) or config.get("r", 1) is None or config.get("rank", 1) is None:
            raise ValueError("Conflicting or missing LoRA rank value.")
        alpha = config.get("lora_alpha")
        rank = config.get("r", config.get("rank"))
    elif sources:
        if len(sources) != 1:
            raise ValueError("Conflicting sources for LoRA alpha or rank.")
        a, r = sources[0]
        try:
            # Safetensors top-level metadata values are strings.
            alpha = float(metadata[a])
            rank = int(metadata[r]) if r in metadata else None
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError("Invalid LoRA alpha or rank.") from error
    else:
        return None, None
    if rank is not None and (type(rank) is not int or not 1 <= rank <= 256):
        raise ValueError("Expected a LoRA rank of 1 to 256.")
    return _checked_alpha(alpha), rank


def layer_alpha(rank, tensor_alpha, metadata):
    """Use alpha = rank only when neither the adapter nor this layer supplies alpha."""
    alpha, declared_rank = metadata
    if declared_rank is not None and declared_rank != rank:
        raise ValueError("LoRA rank in metadata does not match the matrices.")
    if tensor_alpha is not None:
        _checked_alpha(tensor_alpha)
        if alpha is not None and tensor_alpha != alpha:
            raise ValueError("LoRA alpha in metadata conflicts with the layer tensor.")
        return tensor_alpha
    return rank if alpha is None else alpha


def stage_lora(filename, work, component):
    """Pin one bounded, private copy for the whole batch, including lazy tensor reads."""
    path = source_path(filename)
    info = path.lstat()
    if (path.suffix != ".safetensors" or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or not 8 < info.st_size <= 256 * 1024**2):
        raise ValueError("Choose a regular, unlinked LoRA .safetensors file up to 256 MiB.")
    dest = work / "adapter.safetensors"
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW_ANY", os.O_NOFOLLOW)
    with os.fdopen(os.open(path, flags), "rb") as source, dest.open("xb") as target:
        changed = "Adapter changed while reading. Leave the LoRA file in place and retry."
        if not os.path.samestat(os.fstat(source.fileno()), info):
            raise ValueError(changed)
        header = source.read(8)
        if not 0 < int.from_bytes(header, "little") <= min(2 * 1024**2, info.st_size - 8):
            raise ValueError("Invalid or oversized LoRA header.")
        target.write(header)
        remaining = info.st_size - 8
        while remaining:
            block = source.read(min(remaining, 1024**2))
            if not block:
                raise ValueError(changed)
            target.write(block)
            remaining -= len(block)
        if (source.read(1) or os.fstat(source.fileno()).st_ctime_ns != info.st_ctime_ns
                or not os.path.samestat(path.lstat(), info)):
            raise ValueError(changed)
    from safetensors import safe_open
    with safe_open(str(dest), framework="numpy") as tensors:
        metadata_alpha(tensors.metadata(), component)
        names = tensors.keys()
        if (not 2 <= len(names) <= 4096 or any(len(name) > 256 or not name.isprintable() for name in names)
                or not all("lora" in name.lower() or name.endswith(".alpha") for name in names)):
            raise ValueError("Expected a LoRA adapter with 2 to 4096 tensors.")
    return dest
