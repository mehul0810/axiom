"""Local MPS generation and edits from a verified Diffusers snapshot."""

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


def _pipeline(folder, family, index, dtype, *, editing, inpainting):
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
        pipeline = (diffusers.StableDiffusionXLInpaintPipeline if inpainting else
                    diffusers.StableDiffusionXLImg2ImgPipeline if editing else diffusers.StableDiffusionXLPipeline)
        return pipeline(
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
    pipeline = (diffusers.StableDiffusionInpaintPipeline if inpainting else
                diffusers.StableDiffusionImg2ImgPipeline if editing else diffusers.StableDiffusionPipeline)
    return pipeline(
        **components, safety_checker=checker, feature_extractor=processor,
        requires_safety_checker=index.get("requires_safety_checker", True),
    )


def _denoising_mask(mask, factor):
    """Select every latent cell touched by even a single nonzero source pixel."""
    binary = mask.point(lambda value: 255 if value else 0)
    if factor == 1:
        return binary
    from PIL import Image

    if factor not in (2, 4, 8, 16) or any(side % factor for side in mask.size):
        raise ValueError("The mask dimensions must match the model's latent grid.")
    # Diffusers samples the top-left pixel per VAE cell. Reducing a binary
    # mask first keeps thin selections (one white pixel in 16x16 rounds to 1).
    cells = binary.reduce(factor).point(lambda value: 255 if value else 0)
    return cells.resize(mask.size, Image.Resampling.NEAREST)


def renderer(folder, family, prompt, *, width, height, steps, guidance, image=None, mask=None,
             strength=None, negative_prompt=None, lora=None, lora_scale=1.0):
    """Load once and render sequentially with an independent generator per seed."""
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
        pipe = _pipeline(folder, family, index, torch.float16, editing=image is not None, inpainting=mask is not None)
        if negative_prompt is not None and pipe.unet.config.time_cond_proj_dim is not None:
            raise ValueError("This time-conditioned model cannot use a negative prompt.")
        if lora is not None:
            from axiom_sd_lora import apply_lora

            apply_lora(pipe.unet, lora, lora_scale)
    except ImportError as error:
        raise RuntimeError(f"Install the Diffusers image dependencies in local/image-env. {error}") from error

    pipe.enable_attention_slicing()
    pipe.vae.enable_tiling()
    pipe.to("mps")
    options = dict(prompt=prompt, num_inference_steps=steps, guidance_scale=guidance)
    # Img2img infers both dimensions from the already prepared source pixels.
    if image is None or mask is not None:
        options.update(width=width, height=height)
    if image is not None:
        options["image"] = image
        if strength is not None:
            options["strength"] = strength
    if mask is not None:
        # The final composite retains the original mask for exact gray blending.
        options["mask_image"] = _denoising_mask(mask, pipe.vae_scale_factor)
    if negative_prompt is not None:
        options["negative_prompt"] = negative_prompt

    def render(seed):
        with torch.inference_mode():
            result = pipe(**options, generator=torch.Generator(device="cpu").manual_seed(seed))
        return _checked_image(result, index)

    return render


def _checked_image(result, index):
    flags = getattr(result, "nsfw_content_detected", None)
    if isinstance(flags, list) and any(flags):
        raise RuntimeError("The model's safety checker blocked this image. Try a different prompt.")
    if (flags is not None or index.get("safety_checker") not in (None, [None, None])) and (
            not isinstance(flags, list) or len(flags) != 1 or flags[0] is not False):
        raise RuntimeError("The model's safety checker returned no decision. No image saved.")
    if not result.images or len(result.images) != 1 or result.images[0] is None:
        raise RuntimeError("The image model did not return a single image.")
    return result.images[0]


def generate(folder, family, prompt, *, seed, **options):
    return renderer(folder, family, prompt, **options)(seed)
