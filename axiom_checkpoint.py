"""Import one complete SD or SDXL safetensors checkpoint against a verified local base.

Use only tensor conversion routines, never a checkpoint-provided pipeline or loader.
The image interpreter can run this file in isolated mode without the MLX chat stack.
"""

from contextlib import nullcontext
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace


def _convert(weights, folder, family):
    """Map original LDM names or a single component-prefixed Diffusers state dict."""
    parts = ("unet", "vae", "text_encoder") + (("text_encoder_2",) if family == "sdxl" else ())
    if all(key.partition(".")[0] in parts for key in weights):
        return {part: {k.partition(".")[2]: v for k, v in weights.items() if k.startswith(part + ".")}
                for part in parts}

    from diffusers.loaders import single_file_utils as convert

    def config(part):
        return json.loads((folder / part / "config.json").read_text(encoding="utf-8"))

    if family == "sdxl":
        text = ("conditioner.embedders.0.transformer.", "conditioner.embedders.1.model.")
    else:
        text = ("cond_stage_model.transformer.",)
    if not all(k.startswith(("model.diffusion_model.", "first_stage_model.", *text)) for k in weights):
        raise ValueError("Expected a complete SD 1.x or SDXL text-to-image checkpoint without extra components.")
    # Diffusers squeezes legacy 1x1 attention kernels. Never let that
    # transformation crop a larger kernel or conceal an overlapping mapping.
    for name, value in weights.items():
        if name.startswith("first_stage_model.") and ".mid.attn_" in name:
            if value.ndim > 4 or any(d != 1 for d in value.shape[2:]):
                raise ValueError("Expected 1x1 VAE attention projections.")
    result = {
        "unet": convert.convert_ldm_unet_checkpoint(weights, config("unet")),
        "vae": convert.convert_ldm_vae_checkpoint(weights, config("vae")),
        "text_encoder": convert.convert_ldm_clip_checkpoint(weights),
    }
    if family == "sdxl":
        model = SimpleNamespace(config=SimpleNamespace(hidden_size=config("text_encoder_2")["hidden_size"]))
        result["text_encoder_2"] = convert.convert_open_clip_checkpoint(model, weights, prefix=text[1])
    # Fused QKV projections split into three tensors. Every other parameter
    # must map exactly once, apart from OpenCLIP's unused contrastive scale.
    source = {k: v for k, v in weights.items() if k != "conditioner.embedders.1.model.logit_scale"}
    split = sum(k.startswith("conditioner.embedders.1.model.") and k.endswith((".in_proj_weight", ".in_proj_bias"))
                for k in source)
    mapped = [v for part in result.values() for v in part.values()]
    if (any(v is None for v in mapped)
            or len(mapped) != len(source) + 2 * split
            or sum(v.numel() for v in mapped) != sum(v.numel() for v in source.values())):
        raise ValueError("Checkpoint has missing, overlapping or unsupported tensors.")
    return result


def _prepare(request):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    source, base = Path(request["source"]), Path(request["base"])
    output = Path(request["output"]) if request.get("output") else None
    with safe_open(str(source), framework="pt", device="cpu") as checkpoint:
        keys = checkpoint.keys()
        if not 1 <= len(keys) <= 32768 or any(len(k) > 256 or not k.isprintable() for k in keys):
            raise ValueError("Invalid checkpoint tensor names or count.")
        weights = {}
        for name in keys:
            view = checkpoint.get_slice(name)
            shape = view.get_shape()
            allowed = ("I64", "I32") if name.endswith(".position_ids") else ("F16", "BF16", "F32")
            if (view.get_dtype() not in allowed or len(shape) > 6
                    or any(d <= 0 or d > 2**20 for d in shape)):
                raise ValueError("Unsupported checkpoint tensor layout.")
            # The preview runs the same key and shape transformations without loading tensor data.
            weights[name] = checkpoint.get_tensor(name) if output else torch.empty(shape, device="meta")
        converted = _convert(weights, base, request["family"])
        for component, tensors in converted.items():
            files = [n for n in request["files"] if n.startswith(component + "/") and n.endswith(".safetensors")]
            if not files or any(value is None for value in tensors.values()):
                raise ValueError(f"Incomplete {component} weights.")
            expected = {}
            for name in files:
                with safe_open(str(base / name), framework="pt", device="cpu") as original:
                    expected[name] = {key: original.get_slice(key).get_shape() for key in original.keys()}
            names = {key for mapping in expected.values() for key in mapping}
            if component.startswith("text_encoder"):
                # CLIP exports can differ by a redundant wrapper and a generated position buffer.
                if "embeddings.token_embedding.weight" in names:
                    stripped = {k.removeprefix("text_model."): v for k, v in tensors.items()}
                    if len(stripped) != len(tensors):
                        raise ValueError("Overlapping CLIP tensor names.")
                    tensors = stripped
                for key in ("text_model.embeddings.position_ids", "embeddings.position_ids"):
                    if key not in names:
                        tensors.pop(key, None)
            if names != tensors.keys():
                raise ValueError(f"Checkpoint tensor names differ from the base {component}.")
            for name, mapping in expected.items():
                if any(list(tensors[k].shape) != shape for k, shape in mapping.items()):
                    raise ValueError(f"Checkpoint tensor shapes differ from the base {component}.")
                if output:
                    path = output / name
                    path.parent.mkdir(exist_ok=True)
                    save_file({k: tensors[k].contiguous() for k in mapping}, str(path), metadata={"format": "pt"})
    # Keep the base tokenizer, scheduler, configs and any declared safety checker intact.
    if output:
        for name in request["files"]:
            if name.endswith(".safetensors") and name.partition("/")[0] in converted:
                continue
            (output / name).parent.mkdir(exist_ok=True)
            shutil.copyfile(base / name, output / name, follow_symlinks=False)


def _worker(request):
    from axiom_models import LOCAL

    python = os.environ.get("AXIOM_IMAGE_PYTHON") or LOCAL / "image-env/bin/python"
    if not os.access(python, os.X_OK):
        raise ValueError("Install the optional image runtime in SETUP.md before importing a checkpoint.")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TOKENIZERS_PARALLELISM="false")
    try:
        result = subprocess.run([str(python), "-I", "-B", "-c",
                                 "import runpy,sys; runpy.run_path(sys.argv[1])['_main']()",
                                 str(Path(__file__).resolve())],
                                input=json.dumps(request), text=True, capture_output=True,
                                env=env, timeout=600, check=False)
    except subprocess.TimeoutExpired:
        raise ValueError("Checkpoint conversion timed out. No model was installed.") from None
    if result.returncode:
        detail = result.stderr.strip().splitlines()
        message = detail[-1] if detail and detail[-1].startswith("Checkpoint: ") else "Check the image runtime and base model."
        raise ValueError("".join(ch for ch in message[:300] if ch.isprintable()))


def import_checkpoint(source, *, base, alias, kind=None, dry_run=False, width=None, height=None):
    import axiom_hub as hub
    import axiom_memory as memory
    import axiom_models as registry
    from axiom_import import import_model, source_path
    from axiom_resources import model_session

    registry.validate_key(alias)
    if alias in registry.load_registry()["models"] or (registry.LIBRARY / alias).exists():
        raise ValueError("Choose an unused local name with --as.")
    path = source_path(source)
    if kind not in (None, "image") or path.suffix != ".safetensors" or not path.is_file():
        raise ValueError("--base needs a regular local .safetensors image checkpoint without links.")
    info = path.stat()
    if info.st_nlink != 1 or not 8 < info.st_size <= hub.MAX_FILE_BYTES:
        raise ValueError("Choose a single unlinked checkpoint up to 50 GB.")
    with path.open("rb") as stream:
        if not 1 <= int.from_bytes(stream.read(8), "little") <= min(16 * 1024**2, info.st_size - 8):
            raise ValueError("Invalid or oversized safetensors header.")
    width, height = memory.image_dimensions(width, height)
    key, folder, spec = registry.resolve_model_path(base, capability="image")
    if spec.get("backend") != "diffusers" or spec.get("family") not in ("sd", "sdxl"):
        raise ValueError("Choose an installed Stable Diffusion or SDXL Diffusers model for --base.")
    record = registry._matching_install(key, spec)
    extras = sum(item["size"] for name, item in record["files"].items()
                 if not name.endswith(".safetensors") or name.startswith("safety_checker/"))
    size = info.st_size + extras
    capacity = memory.plan_model(size, "image", pixels=width * height)
    required = 2 * size + memory.GIB
    print(f"Checking {spec['family']} checkpoint against {key}. Estimated working set: {capacity.describe()}. "
          f"Allow {required / memory.GIB:.2f} GiB for conversion and installation.", flush=True)
    if not dry_run and min(shutil.disk_usage(p).free for p in (folder, tempfile.gettempdir())) < required:
        raise ValueError("Not enough free space for conversion, import and 1 GiB spare.")
    with tempfile.TemporaryDirectory(prefix="axiom-checkpoint-") as tmp:
        with nullcontext() if dry_run else model_session("checkpoint"):
            registry.check_snapshot(folder, spec)
            _worker(dict(source=str(path), base=str(folder), family=spec["family"],
                         files=list(record["files"]), output=None if dry_run else tmp))
            current = path.lstat()
            if not os.path.samestat(current, info) or current.st_ctime_ns != info.st_ctime_ns:
                raise ValueError("Checkpoint changed during conversion. No model was installed.")
            registry.check_snapshot(folder, spec)
        if dry_run:
            print("Tensor names and dimensions match. No model was installed.")
            return alias
        return import_model(tmp, alias=alias, kind="image", width=width, height=height)


def _main():
    try:
        _prepare(json.load(sys.stdin))
    except Exception as error:
        detail = str(error) if isinstance(error, ValueError) else type(error).__name__
        sys.exit(f"Checkpoint: {detail} Choose a complete safetensors checkpoint and a matching base.")
