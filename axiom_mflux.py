"""Recognize self-contained quantized MFLUX snapshots without importing Metal."""

import json
from math import prod
import os
import re

_DEFAULTS = {"flux2-klein-4b": (4, 1.0), "flux2-klein-base-4b": (50, 3.5),
             "z-image-turbo": (9, 0.0), "z-image": (50, 3.5)}
FAMILIES = frozenset(_DEFAULTS)
_PARTS = ("transformer", "text_encoder", "vae")
_INDEX = "model.safetensors.index.json"
_BITS = (3, 4, 5, 6, 8)
# MFLUX 0.25 uses Qwen3 with one user message and a generation prompt.
# Klein disables thinking. Z-Image leaves the assistant header open.
_QWEN_PROMPT = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
_KLEIN_PROMPT = _QWEN_PROMPT + "<think>\n\n</think>\n\n"
# MLX unflattens numeric path segments into list indices. Bound them before loading.
_KEY = re.compile(r"(?:[a-zA-Z][a-zA-Z_0-9]*|[0-9]{1,2}|2-1)")


def defaults(family):
    if family not in FAMILIES:
        raise ValueError("Unsupported MFLUX family.")
    return _DEFAULTS[family]


def _bits(metadata):
    if not isinstance(metadata, dict) or not isinstance(metadata.get("mflux_version"), str) or not metadata["mflux_version"]:
        raise ValueError("Expected an indexed MFLUX export. Missing MFLUX metadata.")
    level = metadata.get("quantization_level")
    if str(level) not in {str(b) for b in _BITS}:
        raise ValueError("Choose an MFLUX export quantized to 3, 4, 5, 6 or 8 bits.")
    return int(level)


def _layers(keys, prefix, count, parameter):
    layers = {k.split(".")[1] for k in keys if k.startswith(prefix + ".")}
    return (layers == {str(i) for i in range(count)}
            and all(f"{prefix}.{i}.{parameter}" in keys for i in range(count)))


def _families(parts):
    text, tr, vae = parts["text_encoder"], parts["transformer"], parts["vae"]
    if not ({"embed_tokens.weight", "norm.weight"} <= text.keys()
            and _layers(text, "layers", 36, "self_attn.q_proj.weight")):
        raise ValueError("Expected a complete 36-layer Qwen3 text encoder.")
    if ({"context_embedder.weight", "x_embedder.weight", "double_stream_modulation_img.linear.weight"} <= tr.keys()
            and _layers(tr, "transformer_blocks", 5, "attn.to_q.weight")
            and _layers(tr, "single_transformer_blocks", 20, "attn.to_qkv_mlp_proj.weight")
            and {"bn.running_mean", "bn.running_var", "decoder.conv_in.weight"} <= vae.keys()):
        return "flux2-klein-4b", "flux2-klein-base-4b"
    if ({"all_x_embedder.2-1.weight", "cap_embedder.1.weight", "x_pad_token"} <= tr.keys()
            and _layers(tr, "layers", 30, "attention.to_q.weight")
            and _layers(tr, "noise_refiner", 2, "attention.to_q.weight")
            and _layers(tr, "context_refiner", 2, "attention.to_q.weight")
            and "decoder.conv_in.conv.weight" in vae):
        return "z-image-turbo", "z-image"
    raise ValueError("Unsupported MFLUX architecture. Choose a complete FLUX.2 Klein 4B or Z-Image export.")


def _inspect(folder, files, read_object):
    required = {"tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"}
    required.update(f"{part}/{_INDEX}" for part in _PARTS)
    if not required.issubset(files):
        raise ValueError("Expected a complete indexed MFLUX export with a local tokenizer.")
    config = read_object(folder / "tokenizer/tokenizer_config.json")
    if (config.get("tokenizer_class") not in ("Qwen2Tokenizer", "Qwen2TokenizerFast", "TokenizersBackend")
            or any(k in config for k in ("auto_map", "model_file", "tokenizer_file", "vocab_file",
                                         "merges_file", "custom_pipelines", "trust_remote_code"))):
        raise ValueError("Expected a standard Qwen tokenizer without custom code or file overrides.")
    template = config.get("chat_template")
    if template is not None and (not isinstance(template, str) or not template.strip()):
        raise ValueError("Malformed image tokenizer chat template metadata.")
    if "tokenizer/chat_template.jinja" not in files and template is None:
        raise ValueError("The image tokenizer needs a chat template.")
    levels, parts, shards = set(), {}, set()
    for part in _PARTS:
        index = read_object(folder / part / _INDEX)
        levels.add(_bits(index.get("metadata")))
        mapping = index.get("weight_map")
        if not isinstance(mapping, dict) or not 0 < len(mapping) <= 8192:
            raise ValueError(f"Missing or invalid MFLUX {part} weight map.")
        for key, shard in mapping.items():
            segments = key.split(".")
            if (len(key) > 200 or len(segments) > 16 or not all(_KEY.fullmatch(s) for s in segments)
                    or not isinstance(shard, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*\.safetensors", shard)):
                raise ValueError(f"Unsafe MFLUX {part} tensor or shard name.")
            shards.add(f"{part}/{shard}")
        parts[part] = mapping
    if len(levels) != 1 or shards != {f for f in files if f.endswith(".safetensors")}:
        raise ValueError("Inconsistent MFLUX quantization or missing or unindexed weight shards.")
    bits = levels.pop()
    choices = _families(parts)
    # Base and distilled variants share tensor layouts. Older exports without
    # a manifest use the distilled defaults of the pinned MFLUX constructors.
    family = choices[0]
    if "mflux_model.json" in files:
        info = read_object(folder / "mflux_model.json")
        family = info.get("base_model") or info.get("model_name")
        if family not in choices or info.get("quantize", bits) != bits:
            raise ValueError("MFLUX manifest conflicts with the model components.")
    return {"backend": "mflux", "family": family, "bits": bits}, parts


def inspect_export(folder, files, read_object):
    """Inspect only the verified small metadata files during download planning."""
    return _inspect(folder, files, read_object)[0]


def _header(path, bits):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular MFLUX shard.")
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= 8 * 1024**2:
            raise ValueError("Invalid MFLUX safetensors header size.")
        try:
            header = json.loads(stream.read(size))
        except (ValueError, RecursionError) as exc:
            raise ValueError("Invalid MFLUX safetensors header.") from exc
    if not isinstance(header, dict) or _bits(header.pop("__metadata__", None)) != bits:
        raise ValueError("MFLUX shard quantization differs from its index.")
    ranges = []
    for tensor in header.values():
        if not isinstance(tensor, dict):
            raise ValueError("Invalid MFLUX tensor.")
        shape, offsets, dtype = tensor.get("shape"), tensor.get("data_offsets"), tensor.get("dtype")
        if (not isinstance(shape, list) or not 1 <= len(shape) <= 5
                or not all(type(d) is int and 0 < d <= 2**20 for d in shape)
                or not isinstance(offsets, list) or len(offsets) != 2 or not all(type(v) is int for v in offsets)
                or dtype not in ("F16", "BF16", "F32", "U32")
                or offsets[1] - offsets[0] != prod(shape) * (2 if dtype in ("F16", "BF16") else 4)):
            raise ValueError("Invalid MFLUX tensor shape, type or byte range.")
        ranges.append(offsets)
    end = 0
    for start, stop in sorted(ranges):
        if start != end:
            raise ValueError("Invalid or overlapping MFLUX tensor ranges.")
        end = stop
    if end != path.stat().st_size - 8 - size:
        raise ValueError("MFLUX shard payload size differs from header.")
    return header


def verify_export(folder, files, read_object):
    """MFLUX decides how to load a shard from its header, not the index."""
    profile, parts = _inspect(folder, files, read_object)
    bits = profile["bits"]
    shapes = {}
    for part, mapping in parts.items():
        for shard in set(mapping.values()):
            header = _header(folder / part / shard, bits)
            if set(header) != {k for k, v in mapping.items() if v == shard}:
                raise ValueError(f"MFLUX {part} shard contents differ from the weight map.")
            shapes.update((f"{part}.{k}", t["shape"]) for k, t in header.items())
    expected = {"text_encoder.norm.weight": [2560]}
    if profile["family"].startswith("flux2-"):
        expected.update({"transformer.x_embedder.weight": [3072, 128 * bits // 32],
                         "transformer.context_embedder.weight": [3072, 7680 * bits // 32],
                         "vae.decoder.conv_in.weight": [512, 3, 3, 32]})
    else:
        expected.update({"transformer.all_x_embedder.2-1.weight": [3840, 64 * bits // 32],
                         "transformer.cap_embedder.1.weight": [3840, 2560 * bits // 32],
                         "vae.decoder.conv_in.conv.weight": [512, 3, 3, 16]})
    if any(shapes[k] != shape for k, shape in expected.items()):
        raise ValueError("MFLUX weight dimensions do not match the detected architecture.")
    return profile


def load_model(folder, family, bits, *, edit=False, count=1):
    defaults(family)
    if edit and not family.startswith("flux2-"):
        raise ValueError("Reference conditioning needs a FLUX.2 Klein model.")
    if bits not in _BITS or not folder.is_dir():
        raise ValueError("Expected an installed, quantized MFLUX snapshot.")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    options = {}
    try:
        from mflux.callbacks.instances.memory_saver import MemorySaver
        if edit:
            from mflux.models.flux2.variants import Flux2KleinEdit as constructor
        elif family.startswith("flux2-"):
            from mflux.models.flux2.variants import Flux2Klein as constructor
        else:
            from mflux.models.z_image.variants import ZImage as constructor
        if family in ("flux2-klein-base-4b", "z-image"):
            from mflux.models.common.config import ModelConfig
            options["model_config"] = ModelConfig.z_image() if family == "z-image" else ModelConfig.flux2_klein_base_4b()
    except ImportError as error:
        raise RuntimeError(f"Cannot load MFLUX. Check local/image-env and Metal access. {error}") from error
    model = constructor(model_path=str(folder.resolve(strict=True)), **options)
    if model.bits != bits:
        raise ValueError(f"Expected a {bits}-bit checkpoint. Check the installation.")
    # LanguageTokenizer uses str.format when template is set. Never evaluate
    # Jinja from tokenizer_config.json or chat_template.jinja on a user prompt.
    klein = family.startswith("flux2-")
    encoder = model.tokenizers.get("qwen3" if klein else "z_image")
    if encoder is None:
        raise ValueError("Missing the expected MFLUX prompt tokenizer.")
    encoder.template = _KLEIN_PROMPT if klein else _QWEN_PROMPT
    encoder.use_chat_template = False
    encoder.tokenizer.chat_template = None
    # Single renders evict layers as soon as possible. Klein re-encodes
    # the prompt for every seed, even when the prompt hasn't changed.
    if count > 1:
        saver = MemorySaver(model, keep_transformer=True, keep_text_encoder=True, num_seeds=count)
    else:
        saver = MemorySaver(model, keep_transformer=False)
    model.callbacks.register(saver)
    return model


def _image_strength(steps, strength):
    if steps < 2 or strength is None or not 0 < strength <= 1 or steps * strength < 1:
        raise ValueError("MFLUX image edits need at least two steps and one active denoising step.")
    # MFLUX 0.25 skips floor(steps * image_strength) steps. Zero makes
    # Klein ignore the source entirely. Keep one encoding step even at
    # strength 1 and use the middle of the bucket to avoid float rounding.
    skipped = max(1, steps - int(steps * strength))
    return (skipped + 0.5) / steps


def renderer(folder, family, bits, prompt, *, width, height, steps, guidance, count=1,
             image=None, references=(), strength=None, negative_prompt=None, lora=None, lora_scale=1.0):
    """Load once and render sequentially using local, preprocessed PNG paths."""
    options = dict(prompt=prompt, width=width, height=height, num_inference_steps=steps, guidance=guidance)
    if references:
        if image is not None or strength is not None:
            raise ValueError("Choose either reference conditioning or an image with denoising strength.")
        options["image_paths"] = list(references)
    elif image is not None:
        options.update(image_path=image, image_strength=_image_strength(steps, strength))
    elif strength is not None:
        raise ValueError("Denoising strength requires an input image.")
    if negative_prompt is not None:
        if family != "z-image" or guidance <= 1:
            raise ValueError("MFLUX negative prompts need Z-Image base with --guidance above 1.")
        options["negative_prompt"] = negative_prompt
    model = load_model(folder, family, bits, edit=bool(references), count=count)
    if lora is not None:
        from axiom_mflux_lora import apply_lora
        apply_lora(model.transformer, family, lora, lora_scale)

    def render(seed):
        return model.generate_image(seed=seed, **options).image

    return render
