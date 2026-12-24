"""Plan one offline image job before starting a model or publishing any files."""

from dataclasses import dataclass
from math import prod

import axiom_image_inputs as pixels
from axiom_image_lora import stage_lora
from axiom_memory import image_dimensions, plan_model
import axiom_mflux
from axiom_models import read_object


def validate(args):
    if args.prompt is None:
        if not args.input or args.upscale == 1:
            raise ValueError("Enter a prompt, or use --input FILE --upscale 2 or 4 for local resizing.")
        if (args.model is not None or args.steps is not None or args.guidance is not None
                or args.width is not None or args.height is not None or args.seed is not None
                or args.strength is not None or args.mask or args.outpaint or args.reference
                or args.lora or args.negative_prompt is not None or args.count != 1):
            raise ValueError("Upscaling without a prompt accepts one input, scale and output. Omit generation options.")
    for prompt in (args.prompt, args.negative_prompt):
        if prompt is not None and (not prompt.strip() or len(prompt) > 4096):
            raise ValueError("Use nonblank prompts of at most 4096 characters each.")
    if args.steps is not None and not 1 <= args.steps <= 100:
        raise ValueError("Choose 1 to 100 steps.")
    if args.guidance is not None and not 0 <= args.guidance <= 20:
        raise ValueError("Choose a guidance scale from 0 to 20.")
    if not 1 <= args.count <= 8:
        raise ValueError("Choose 1 to 8 images with --count.")
    if args.seed is not None and not 0 <= args.seed <= 2**32 - args.count:
        raise ValueError("All consecutive seeds must fit in 0–4294967295. Lower --seed or --count.")
    if args.strength is not None and not 0 < args.strength <= 1:
        raise ValueError("Choose --strength above 0 and at most 1.")
    if not args.input and (args.mask or args.outpaint or args.strength is not None):
        raise ValueError("--mask, --outpaint and --strength require --input FILE.")
    if args.outpaint and args.width is None and args.height is None:
        raise ValueError("Specify a larger --width or --height for --outpaint.")
    if len(args.reference) > 2:
        raise ValueError("Use up to two --reference images.")
    if args.lora_scale is not None and (not args.lora or not 0 < args.lora_scale <= 2):
        raise ValueError("--lora-scale requires --lora FILE and a scale above 0 and at most 2.")
    image_dimensions(args.width, args.height)


def _canvas(args, source):
    if source is None:
        return image_dimensions(args.width, args.height)
    if args.outpaint:
        return image_dimensions(args.width or source.width, args.height or source.height)
    # Keep the source aspect ratio when inferring a missing dimension.
    if args.width and args.height:
        return args.width, args.height
    if args.width:
        ratio = args.width / source.width
    elif args.height:
        ratio = args.height / source.height
    else:
        ratio = min(1024 / max(source.size), max(1.0, 256 / min(source.size)))
    size = tuple(round(side * ratio / 16) * 16 for side in source.size)
    try:
        return image_dimensions(*size)
    except ValueError:
        raise ValueError("This aspect ratio needs explicit --width and --height from 256 to 1024.") from None


def _settings(args, folder, spec):
    family = spec.get("family", "flux2-klein-4b")
    mflux = spec.get("backend", "mflux") == "mflux"
    if mflux:
        steps, guidance = axiom_mflux.defaults(family)
        if (family in ("flux2-klein-4b", "z-image-turbo") and args.guidance is not None
                and args.guidance != guidance):
            raise ValueError(f"{family} requires --guidance {guidance}. Omit the override to use its default.")
    else:
        turbo = spec["repo"].lower() == "stabilityai/sdxl-turbo"
        steps, guidance = (4, 0.0) if turbo else (25, 7.5 if family == "sd" else 5.0)
    steps = args.steps or steps
    if args.guidance is not None:
        guidance = args.guidance
    if args.negative_prompt is not None:
        if (mflux and family != "z-image") or guidance <= 1:
            raise ValueError("Negative prompts require SD, SDXL or Z-Image base with --guidance above 1.")
        if not mflux and read_object(folder / "unet/config.json").get("time_cond_proj_dim") is not None:
            raise ValueError("This time-conditioned model cannot use a negative prompt.")
    if args.reference and not family.startswith("flux2-klein"):
        raise ValueError("Use a FLUX.2 Klein model for --reference or try --input for image-to-image.")
    if args.outpaint and mflux and not family.startswith("flux2-klein"):
        raise ValueError("Choose FLUX.2 Klein, SD or SDXL for --outpaint.")
    return family, mflux, steps, guidance


@dataclass
class Job:
    size: tuple
    options: dict
    source: object = None
    mask: object = None
    family: str = ""
    mflux: bool = False
    reference_pixels: int = 0

    def budget(self, spec, upscale):
        # The batch is serial. Budget one render plus all reference tokens,
        # adapter conversion buffers and optional high-resolution output.
        extra = prod(self.size) * 16 * upscale**2 if upscale > 1 else 0
        if adapter := self.options.get("lora"):
            extra += adapter.stat().st_size * 4
        return plan_model(spec.get("size", 0) + extra, "image", pixels=prod(self.size) + self.reference_pixels)

    def renderer(self, folder, spec, prompt, count):
        if self.mflux:
            return axiom_mflux.renderer(folder, self.family, spec["bits"], prompt, count=count, **self.options)
        import axiom_diffusers
        if count == 1:
            return lambda seed: axiom_diffusers.generate(folder, self.family, prompt, seed=seed, **self.options)
        return axiom_diffusers.renderer(folder, self.family, prompt, **self.options)


def prepare(args, folder, spec, work):
    family, mflux, steps, guidance = _settings(args, folder, spec)
    source = pixels.read_image(args.input) if args.input else None
    width, height = size = _canvas(args, source)
    options = dict(width=width, height=height, steps=steps, guidance=guidance)
    if args.negative_prompt:
        options["negative_prompt"] = args.negative_prompt
    if args.lora:
        adapter = stage_lora(args.lora, work, "transformer" if mflux else "unet")
        options.update(lora=adapter, lora_scale=args.lora_scale or 1.0)
    job = Job(size, options, family=family, mflux=mflux)
    references = []
    if source is not None:
        mask = pixels.read_image(args.mask, mask=True) if args.mask else None
        job.source, job.mask = pixels.prepare_edit(source, size, mask=mask, outpaint=args.outpaint)
        # KleinEdit conditions on the unmodified canvas. A supplied strength
        # selects Klein's latent img2img path instead. Both protect black pixels.
        if family.startswith("flux2-klein") and job.mask is not None and args.strength is None:
            references.append(job.source)
        else:
            strength = args.strength or (1.0 if job.mask is not None and not mflux else 0.75)
            if steps * strength < 1 or (mflux and steps < 2):
                raise ValueError("Increase --steps or --strength for at least one denoising step. MFLUX needs two steps.")
            options.update(image=job.source, strength=strength)
            if mflux:
                options["image"] = work / "input.png"
                job.source.save(options["image"], format="PNG")
            elif job.mask is not None:
                options["mask"] = job.mask
        if args.outpaint:
            # Send the full binary margin to native inpainting. Only the final
            # blend uses the softer boundary against the edge-filled canvas.
            job.mask = pixels.margin_blend(size, source.size)
    for path in args.reference:
        image = pixels.read_image(path)
        image.thumbnail((max(size), max(size)))
        if min(image.size) < 16:
            raise ValueError("A reference must be at least 16 pixels per side after fitting the render size.")
        references.append(image)
    if references:
        paths = []
        for i, image in enumerate(references):
            path = work / f"reference-{i}.png"
            image.save(path, format="PNG")
            paths.append(path)
            job.reference_pixels += prod(image.size)
        options["references"] = tuple(paths)
    return job
