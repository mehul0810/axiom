"""Apply one local, non-baked transformer adapter with the pinned MFLUX runtime."""

from axiom_image_lora import layer_alpha, metadata_alpha


def _targets(mapping, names):
    """Resolve every key through trusted SDK paths before changing any layer."""
    # MFLUX accepts partially matched files. Restrict its mapping to direct
    # A/B projections so fused-key transforms cannot discard tensor rows.
    matches = {}
    for target in mapping:
        if target.up_transform or target.down_transform:
            continue
        for slot, patterns in (("lora_A", target.possible_down_patterns),
                               ("lora_B", target.possible_up_patterns),
                               ("alpha", target.possible_alpha_patterns)):
            for pattern in patterns:
                # The longest supported stack is the 30-block Z-Image transformer.
                for block in range(30 if "{block}" in pattern else 1):
                    full = pattern.format(block=block)
                    for name in {full, full.removesuffix(".weight")} & names:
                        value = (target.model_path.format(block=block), slot)
                        if matches.setdefault(name, value) != value:
                            raise ValueError("Ambiguous MFLUX LoRA target.")
    if not names or matches.keys() != names:
        raise ValueError("Use a matching transformer LoRA with direct A/B or down/up matrices for every layer.")
    result = {}
    for name, (path, slot) in matches.items():
        fields = result.setdefault(path, {})
        if slot in fields:
            raise ValueError("More than one LoRA tensor maps to the same projection.")
        fields[slot] = name
    if any(not {"lora_A", "lora_B"} <= fields.keys() for fields in result.values()):
        raise ValueError("Incomplete LoRA matrix pair.")
    return result


def _check_dimensions(source, fields, inputs, outputs):
    shapes = {}
    for slot, name in fields.items():
        view = source.get_slice(name)
        if view.get_dtype() not in ("F16", "F32", "BF16"):
            raise ValueError("Expected FP16, BF16 or FP32 LoRA tensors.")
        shapes[slot] = view.get_shape()
    a, b = shapes["lora_A"], shapes["lora_B"]
    if (len(a) != 2 or not 1 <= a[0] <= 256 or a[1] != inputs
            or b != [outputs, a[0]] or shapes.get("alpha", []) not in ([], [1])):
        raise ValueError("LoRA dimensions do not match this model. Choose a compatible adapter of rank 1–256.")
    return a[0]


def apply_lora(transformer, family, path, scale):
    """Attach validated low-rank layers in memory without resolving any external model IDs."""
    if not 0 < scale <= 2:
        raise ValueError("Choose a LoRA scale above 0 and at most 2.")

    import mlx.core as mx
    import mlx.nn as nn
    from mflux.models.common.lora.mapping.lora_loader import LoRALoader
    from safetensors import safe_open
    if family.startswith("flux2-"):
        from mflux.models.flux2.weights.flux2_lora_mapping import Flux2LoRAMapping as mapping
    else:
        from mflux.models.z_image.weights.z_image_lora_mapping import ZImageLoRAMapping as mapping

    pending = {}
    with safe_open(str(path), framework="mlx") as source:
        metadata = metadata_alpha(source.metadata(), "transformer")
        targets = _targets(mapping.get_mapping(), set(source.keys()))
        for module, fields in targets.items():
            try:
                base = LoRALoader._get_target_module(transformer, module)
            except (AttributeError, IndexError, KeyError):
                raise ValueError("This LoRA targets layers missing from the selected model.") from None
            if not isinstance(base, (nn.Linear, nn.QuantizedLinear)):
                raise ValueError("Expected a linear transformer projection.")
            outputs, inputs = base.weight.shape
            if isinstance(base, nn.QuantizedLinear):
                inputs = inputs * 32 // base.bits
            rank = _check_dimensions(source, fields, inputs, outputs)
            matrices = {key: source.get_tensor(fields[key]).T for key in ("lora_A", "lora_B")}
            tensor_alpha = source.get_tensor(fields["alpha"]).item() if "alpha" in fields else None
            alpha = layer_alpha(rank, tensor_alpha, metadata)
            # MFLUX folds alpha/rank into B at inference. Fold it once here,
            # then check the actual result before installing any projection.
            if alpha != rank:
                matrices["lora_B"] = matrices["lora_B"] * (alpha / rank)
            pending[module] = matrices
        finite = [mx.all(mx.isfinite(data[key])) for data in pending.values() for key in ("lora_A", "lora_B")]
        if not mx.all(mx.stack(finite)).item():
            raise ValueError("LoRA contains non-finite weights.")
    for module, matrices in pending.items():
        if not LoRALoader._apply_lora_matrices_to_target(transformer, module, matrices, scale, role=None):
            raise ValueError("Could not apply every LoRA projection. Choose an adapter for the selected model.")
