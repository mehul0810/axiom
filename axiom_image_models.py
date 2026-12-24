"""Select a complete, local text-to-image pipeline before staging any weights."""

import json
from math import prod
from pathlib import Path
import tempfile

import axiom_hub as hub
from axiom_memory import image_estimate as memory_estimate, plan_model

SCHEDULERS = frozenset({
    "DDIMScheduler", "PNDMScheduler", "EulerDiscreteScheduler", "EulerAncestralDiscreteScheduler",
    "DPMSolverMultistepScheduler", "DPMSolverSinglestepScheduler", "DDPMScheduler",
    "LCMScheduler", "HeunDiscreteScheduler", "UniPCMultistepScheduler",
})
_COMPONENTS = ("text_encoder", "transformer", "vae")
_NATIVE_INDEX = {f"{p}/model.safetensors.index.json" for p in _COMPONENTS}
_NATIVE_CONFIG = _NATIVE_INDEX | {"tokenizer/tokenizer_config.json", "mflux_model.json",
                                   "tokenizer/chat_template.jinja"}
_ENCODERS = ("text_encoder", "text_encoder_2", "safety_checker")
_SD_PARTS = (*_ENCODERS, "unet", "vae")
_TOKENIZERS = ("tokenizer", "tokenizer_2")
_CLIP = ("CLIPTokenizer", "CLIPTokenizerFast")
_LIMITS = {
    "model_max_length": 512, "max_position_embeddings": 512, "num_hidden_layers": 48,
    "hidden_size": 2048, "intermediate_size": 8192, "projection_dim": 4096, "vocab_size": 128000,
    "num_train_timesteps": 10000, "latent_channels": 16, "in_channels": 16, "out_channels": 16,
    "num_class_embeds": 4096, "time_embedding_dim": 4096, "time_cond_proj_dim": 4096,
    "projection_class_embeddings_input_dim": 4096, "addition_time_embed_dim": 1024,
    "conv_in_kernel": 9, "conv_out_kernel": 9, "image_size": 1024, "sample_size": 2048,
    "height": 1024, "width": 1024, "shortest_edge": 1024, "patch_size": 64,
}
_BLOCK_LIMITS = {
    "layers_per_block": 4, "block_out_channels": 2048, "attention_head_dim": 256,
    "num_attention_heads": 128, "cross_attention_dim": 4096, "transformer_layers_per_block": 12,
    "reverse_transformer_layers_per_block": 12,
}


def _bounded(value, maximum, depth=0):
    if depth and isinstance(value, list):
        return 1 <= len(value) <= 5 and all(_bounded(n, maximum, depth - 1) for n in value)
    return type(value) is int and 1 <= value <= maximum


def _safe_config(config):
    if isinstance(config, dict):
        for key, value in config.items():
            if key in {"_module", "_attn_implementation", "auto_map", "model_file", "custom_pipeline",
                       "quantization_config", "trust_remote_code", "tokenizer_file", "vocab_file",
                       "merges_file", "configuration_files", "adapter_config"} and value:
                raise ValueError(f"Custom loaders, external files and quantizers are unsupported ({key}).")
            if value is None:
                continue
            if key in _LIMITS and not _bounded(value, _LIMITS[key]):
                raise ValueError(f"Unsupported image model setting: {key}.")
            if key in _BLOCK_LIMITS:
                depth = 2 if key.endswith("transformer_layers_per_block") else 1
                if not _bounded(value, _BLOCK_LIMITS[key], depth):
                    raise ValueError(f"Unsupported diffusion setting: {key}.")
            if key in ("block_out_channels", "down_block_types", "up_block_types") and (
                    not isinstance(value, list) or not 1 <= len(value) <= 5):
                raise ValueError(f"Unsupported diffusion blocks: {key}.")
            if key in ("size", "crop_size") and not isinstance(value, dict) and not _bounded(value, 1024):
                raise ValueError(f"Unsupported processor setting: {key}.")
            _safe_config(value)
    elif isinstance(config, list):
        for value in config:
            _safe_config(value)


def sd_family(index):
    """Allow only component contracts the fixed local constructors can honor."""
    _safe_config(index)
    cls = index.get("_class_name")
    if cls not in ("StableDiffusionPipeline", "StableDiffusionXLPipeline"):
        raise ValueError("Unsupported pipeline. Choose Stable Diffusion, SDXL or a supported MFLUX export.")
    xl = cls == "StableDiffusionXLPipeline"
    allowed = {
        "unet": ("diffusers", ("UNet2DConditionModel",)),
        "vae": ("diffusers", ("AutoencoderKL",)),
        "scheduler": ("diffusers", SCHEDULERS),
        "text_encoder": ("transformers", ("CLIPTextModel",)),
        "tokenizer": ("transformers", _CLIP),
    }
    if xl:
        allowed["text_encoder_2"] = ("transformers", ("CLIPTextModelWithProjection",))
        allowed["tokenizer_2"] = ("transformers", _CLIP)
    if index.get("requires_safety_checker") and index.get("safety_checker") in (None, [None, None]):
        raise ValueError("This pipeline requires a safety checker but does not supply one. Choose a complete export.")
    if index.get("safety_checker") not in (None, [None, None]):
        if xl:
            raise ValueError("Unsupported SDXL safety checker. Choose a compatible pipeline.")
        allowed["safety_checker"] = ("stable_diffusion", ("StableDiffusionSafetyChecker",))
        allowed["feature_extractor"] = ("transformers", ("CLIPImageProcessor", "CLIPFeatureExtractor"))
    for name, (library, classes) in allowed.items():
        part = index.get(name)
        if (not isinstance(part, list) or len(part) != 2 or part[0] != library
                or not isinstance(part[1], str) or part[1] not in classes):
            raise ValueError(f"Missing or unsupported {name} component for {cls}.")
    for name, value in index.items():
        if name in allowed or name in ("_class_name", "_diffusers_version", "_name_or_path"):
            continue
        if name in ("image_encoder", "feature_extractor", "safety_checker") and value in (None, [None, None]):
            continue
        if xl and name == "add_watermarker" and (value is None or isinstance(value, bool)):
            continue
        if name in ("requires_safety_checker", "force_zeros_for_empty_prompt") and isinstance(value, bool):
            continue
        raise ValueError("Unsupported additional pipeline component or setting.")
    return "sdxl" if xl else "sd"


def _subset(plan, names):
    missing = names.difference(plan["files"])
    if missing:
        raise ValueError(f"Incomplete image snapshot. Missing {min(missing)}.")
    files = {name: meta for name, meta in plan["files"].items() if name in names}
    return {**plan, "files": files, "size": hub.manifest_size(files, sizes_only=plan.get("local_preview") is True)}


def _weights(part, files, folder, read):
    stem = "model" if part in _ENCODERS else "diffusion_pytorch_model"
    for variant in (".fp16", ""):
        name = f"{part}/{stem}{variant}.safetensors"
        if name in files:
            return {name}
        index = f"{part}/{stem}.safetensors.index{variant}.json"
        if index in files:
            data = read(folder / index)
            mapping = data.get("weight_map")
            if (not isinstance(data.get("metadata"), dict) or not isinstance(mapping, dict)
                    or not 0 < len(mapping) <= 16384 or
                    any(not isinstance(v, str) or "/" in v or not v.endswith(".safetensors")
                        or f"{part}/{v}" not in files for v in mapping.values())):
                raise ValueError(f"Invalid or missing {part} safetensors shards.")
            return {index} | {f"{part}/{v}" for v in mapping.values()}
    raise ValueError(f"Missing {part} safetensors weights. Pickle and single-file models are unsupported.")


def _sd_plan(folder, plan, read):
    files = plan["files"]
    index = read(folder / "model_index.json")
    family = sd_family(index)
    names = {"model_index.json", "scheduler/scheduler_config.json"}
    if any(n.startswith("safety_checker/") for n in files) and index.get("safety_checker") in (None, [None, None]):
        raise ValueError("Safety checker files do not match the pipeline declaration.")
    for part in _SD_PARTS:
        if index.get(part) in (None, [None, None]):
            continue
        names.add(f"{part}/config.json")
        names.update(_weights(part, files, folder, read))
        if part == "safety_checker":
            names.add("feature_extractor/preprocessor_config.json")
    for part in _TOKENIZERS:
        if part not in index:
            continue
        names.update(f"{part}/{n}" for n in ("vocab.json", "merges.txt", "tokenizer_config.json"))
        names.update(f"{part}/{n}" for n in ("special_tokens_map.json", "added_tokens.json", "tokenizer.json")
                     if f"{part}/{n}" in files)
    selected = _subset(plan, names)
    for name in sorted(names):
        if not name.endswith("config.json"):
            continue
        config = read(folder / name)
        _safe_config(config)
        part = name.split("/")[0]
        if part in ("scheduler", "vae", "unet") and config.get("_class_name") != index[part][1]:
            raise ValueError(f"Unexpected class in {name}.")
        if part in _ENCODERS and config.get("architectures", [index[part][1]]) != [index[part][1]]:
            raise ValueError(f"Unsupported architecture in {name}.")
        if part in _TOKENIZERS and config.get("tokenizer_class", "CLIPTokenizer") not in _CLIP:
            raise ValueError("Only standard CLIP tokenizers are supported.")
        if part == "unet" and (config.get("in_channels") != 4 or config.get("out_channels", 4) != 4):
            raise ValueError("Expected a four-channel text-to-image UNet.")
    return selected, {"backend": "diffusers", "family": family}


def _metadata(files):
    if "model_index.json" in files and "unet/config.json" in files:
        return {n for n in files if n == "model_index.json" or n.endswith(
            ("/config.json", "/scheduler_config.json", "/tokenizer_config.json", "/preprocessor_config.json",
             ".safetensors.index.json", ".safetensors.index.fp16.json"))}
    if _NATIVE_INDEX <= files.keys():
        return _NATIVE_CONFIG.intersection(files)
    raise ValueError("Expected a complete Stable Diffusion, SDXL or MFLUX image export.")


def _inspect(folder, plan, read, *, full):
    import axiom_mflux

    files = plan["files"]
    tokenizer_bytes = sum(meta["size"] for name, meta in files.items()
                          if name.partition("/")[0] in _TOKENIZERS)
    if tokenizer_bytes > 32 * 1024**2:
        raise ValueError("Image tokenizer assets exceed 32 MiB.")
    if "model_index.json" in files and "unet/config.json" in files:
        return _sd_plan(folder, plan, read)
    names = _NATIVE_CONFIG.intersection(files) | {"tokenizer/tokenizer.json"}
    names.update(n for n in files if n.endswith(".safetensors") and n.partition("/")[0] in _COMPONENTS)
    selected = _subset(plan, names)
    inspect = axiom_mflux.verify_export if full else axiom_mflux.inspect_export
    return selected, inspect(folder, selected["files"], read)


def preflight(plan, read):
    metadata = _subset(plan, _metadata(plan["files"]))
    if metadata["size"] > 8 * 1024**2:
        raise ValueError("Image configuration exceeds 8 MiB.")
    with tempfile.TemporaryDirectory(prefix="axiom-image-config-") as tmp:
        folder = Path(tmp).resolve()
        hub.download_plan(metadata, folder)
        return _inspect(folder, plan, read, full=False)


def _check_headers(folder, files, read, *, mlx=False):
    # Inspect on disk without importing either GPU backend in the model manager.
    expected = {}
    for name in files:
        if ".safetensors.index" in name and name.endswith(".json"):
            mapping = read(folder / name).get("weight_map")
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError("Invalid safetensors shard index.")
            for key, shard in mapping.items():
                if not isinstance(shard, str) or "/" in shard:
                    raise ValueError("Invalid safetensors shard name.")
                location = f"{name.split('/')[0]}/{shard}" if "/" in name else shard
                if location not in files:
                    raise ValueError("Missing safetensors shard.")
                expected.setdefault(location, set()).add(key)
    for name, meta in files.items():
        if not name.endswith(".safetensors"):
            continue
        with (folder / name).open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 0 < length <= min(meta["size"] - 8, 16 * 1024**2):
                raise ValueError(f"Invalid safetensors header in {name}.")
            header = json.loads(stream.read(length))
        if not isinstance(header, dict):
            raise ValueError(f"Invalid safetensors metadata in {name}.")
        header.pop("__metadata__", None)
        if name in expected and expected[name] != header.keys():
            raise ValueError(f"Tensor names differ from the shard index in {name}.")
        widths = {"F16": 2, "F32": 4, "BF16": 2, "I64": 8, "I32": 4, "BOOL": 1}
        if mlx:
            widths.update(U32=4, I8=1, U8=1, U16=2, I16=2, U64=8)
        spans = []
        for tensor in header.values():
            if not isinstance(tensor, dict) or not isinstance(tensor.get("dtype"), str):
                raise ValueError(f"Invalid tensor in {name}.")
            shape, offsets = tensor.get("shape"), tensor.get("data_offsets")
            width = widths.get(tensor["dtype"])
            if (not width or not isinstance(shape, list) or len(shape) > 8
                    or any(type(n) is not int or not 0 <= n <= 2**31 for n in shape)
                    or not isinstance(offsets, list) or len(offsets) != 2
                    or any(type(n) is not int for n in offsets)
                    or offsets[1] - offsets[0] != prod(shape) * width):
                raise ValueError(f"Unsupported tensor layout in {name}.")
            spans.append(offsets)
        end = 0
        for start, stop in sorted(spans):
            if start != end:
                raise ValueError(f"Invalid tensor offsets in {name}.")
            end = stop
        if not spans or end != meta["size"] - 8 - length:
            raise ValueError(f"Invalid tensor data size in {name}.")


def verify(folder, plan, profile, read):
    """Re-derive the backend from verified files, never from a saved class path."""
    selected, found = _inspect(folder, plan, read, full=True)
    if found != profile or selected["files"] != plan["files"]:
        raise ValueError("Image profile does not match the installed snapshot.")
    if found["backend"] == "diffusers":
        _check_headers(folder, plan["files"], read)


def check_memory(size, pixels=512 * 512):
    return plan_model(size, "image", pixels=pixels).budget_gib
