"""Single-image MPS inference from an already verified local Diffusers snapshot."""

import os

from axiom_models import read_object
from axiom_image_models import SCHEDULERS, sd_family


def _weights(cls, directory, dtype):
    # Different components of one export can have different file variants.
    # The native sharded index names put the variant immediately before .json.
    index = next(directory.glob("*.safetensors.index*.json"), None)
    half = index.name.endswith(".fp16.json") if index else any(directory.glob("*.fp16.safetensors"))
    model, info = cls.from_pretrained(
        str(directory), dtype=dtype, variant="fp16" if half else None, use_safetensors=True,
        local_files_only=True, low_cpu_mem_usage=True, output_loading_info=True,
    )
    if any(info.get(field) for field in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete or incompatible {directory.name} weights. Choose a complete export.")
    return model


def _pipeline(folder, family, index, dtype):
    import diffusers
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    # Never pass a repository-provided pipeline, module name or import path
    # to an auto-loader. The scheduler is the only configurable class.
    scheduler = index["scheduler"][1]
    if scheduler not in SCHEDULERS:
        raise ValueError("Unsupported Diffusers scheduler.")
    components = dict(
        scheduler=getattr(diffusers, scheduler).from_pretrained(str(folder / "scheduler"), local_files_only=True),
        tokenizer=CLIPTokenizer.from_pretrained(str(folder / "tokenizer"), local_files_only=True),
        text_encoder=_weights(CLIPTextModel, folder / "text_encoder", dtype),
        vae=_weights(diffusers.AutoencoderKL, folder / "vae", dtype),
        unet=_weights(diffusers.UNet2DConditionModel, folder / "unet", dtype),
    )
    if family == "sdxl":
        return diffusers.StableDiffusionXLPipeline(
            **components,
            tokenizer_2=CLIPTokenizer.from_pretrained(str(folder / "tokenizer_2"), local_files_only=True),
            text_encoder_2=_weights(CLIPTextModelWithProjection, folder / "text_encoder_2", dtype),
            force_zeros_for_empty_prompt=index.get("force_zeros_for_empty_prompt", True),
            add_watermarker=index.get("add_watermarker"),
        )

    checker = processor = None
    if index.get("safety_checker") not in (None, [None, None]):
        from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
        from transformers import CLIPImageProcessorPil

        checker = _weights(StableDiffusionSafetyChecker, folder / "safety_checker", dtype)
        processor = CLIPImageProcessorPil.from_pretrained(str(folder / "feature_extractor"), local_files_only=True)
    return diffusers.StableDiffusionPipeline(
        **components, safety_checker=checker, feature_extractor=processor,
        requires_safety_checker=index.get("requires_safety_checker", True),
    )


def generate(folder, family, prompt, *, seed, width, height, steps, guidance):
    """Use one local pipeline per CLI process, without importing MLX or MFLUX."""
    folder = folder.resolve(strict=True)
    index = read_object(folder / "model_index.json")
    if family not in ("sd", "sdxl") or sd_family(index) != family:
        raise ValueError("The installed image pipeline does not match its model metadata.")
    try:
        import torch

        if not torch.backends.mps.is_available():
            raise RuntimeError("PyTorch MPS is unavailable. Use the Apple Silicon image environment with Metal access.")
        # Restrict the allocator to Metal's recommended working set. Respect a
        # tighter user limit. PyTorch interprets zero as unlimited.
        ratio = float(os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO", 1))
        torch.mps.set_per_process_memory_fraction(ratio if 0 < ratio < 1 else 1.0)
        pipe = _pipeline(folder, family, index, torch.float16)
    except ImportError as error:
        raise RuntimeError(f"Install the Diffusers image dependencies in local/image-env. {error}") from error

    pipe.enable_attention_slicing()
    pipe.vae.enable_tiling()
    pipe.to("mps")
    with torch.inference_mode():
        result = pipe(prompt=prompt, width=width, height=height, num_inference_steps=steps,
                      guidance_scale=guidance, generator=torch.Generator(device="cpu").manual_seed(seed))
    flags = getattr(result, "nsfw_content_detected", None)
    if flags is not None and any(flags):
        raise RuntimeError("The model's safety checker blocked this image. Try a different prompt.")
    if index.get("safety_checker") not in (None, [None, None]) and flags != [False]:
        raise RuntimeError("The model's safety checker returned no decision. No image saved.")
    if not result.images or len(result.images) != 1 or result.images[0] is None:
        raise RuntimeError("The image model did not return a single image.")
    return result.images[0]
