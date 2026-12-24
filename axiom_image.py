"""Generate and edit PNGs offline. All paths are local. Existing files are kept."""

import argparse
from math import prod
import os
from pathlib import Path
import secrets
import shutil
import sys
import tempfile

import axiom_image_inputs as pixels
from axiom_image_output import save_batch
import axiom_image_plan as jobs
import axiom_models
from axiom_resources import Planner, add_power_option, model_session

IMAGES = axiom_models.LOCAL / "images"


def _destination(output, seed):
    if output is None:
        if IMAGES.resolve() != IMAGES:
            raise ValueError("Choose --output outside the linked images directory.")
        output = IMAGES / f"axiom-{seed}.png"
    else:
        output = Path(output).expanduser()
        if not output.parent.is_dir():
            raise ValueError("Choose an existing directory for --output.")
    target = output.parent.resolve() / output.name
    if target.suffix.lower() != ".png":
        raise ValueError("Choose a new .png file for --output.")
    if any(target.is_relative_to(root) for root in axiom_models.storage_roots()):
        raise ValueError("Choose --output outside the installed model directories.")
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"{target} already exists. Choose a new --output.")
    return target


def _outputs(args):
    if args.prompt is None:
        name = Path(args.input).stem
        return [(None, _destination(args.output, f"{name}-{args.upscale}x"))]
    seed = args.seed if args.seed is not None else secrets.randbits(32) % (2**32 - args.count + 1)
    outputs = []
    for i in range(args.count):
        path = args.output
        if path is not None and args.count > 1:
            path = path.with_name(f"{path.stem}-{i+1:02}{path.suffix}")
        outputs.append((seed + i, _destination(path, seed + i)))
    return outputs


def _check_plan(plan, job):
    if plan.profile == "low" and prod(job.size) + job.reference_pixels > 512 * 512:
        raise ValueError(f"{plan.reason}. Use at most 262144 pixels across canvas and references or retry later.")


def _save_batch(args, outputs, size, key, render):
    if args.output is None:
        IMAGES.mkdir(parents=True, exist_ok=True)
    save_batch(outputs, size, key, render)


def _preview(outputs, size, label):
    parent = outputs[0][1].parent
    volume = next(p for p in (parent, *parent.parents) if p.is_dir())
    if shutil.disk_usage(volume).free < (prod(size) * 4 + 65536) * len(outputs):
        raise ValueError("Insufficient space for the PNGs. Reduce --count or --upscale or choose another volume.")
    if label:
        print(f"Preview only. {label}. Final size {size[0]}x{size[1]}.")
        for seed, path in outputs:
            print(f"{path}" + (f" (seed {seed})" if seed is not None else ""))
        print("No files saved. Model and adapter loading require a real render.")


def _run(args):
    outputs = _outputs(args)
    if args.prompt is None:
        source = pixels.read_image(args.input)
        size = tuple(side * args.upscale for side in source.size)
        if max(size) > pixels.MAX_OUTPUT:
            raise ValueError("Upscaled output exceeds 4096 pixels per side. Choose a smaller source or scale.")
        _preview(outputs, size, "Lanczos upscale without inference" if args.dry_run else "")
        if not args.dry_run:
            _save_batch(args, outputs, size, "Lanczos", lambda _: pixels.finish(source, upscale=args.upscale))
        return
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    key, folder, spec = axiom_models.resolve_model_path(args.model, capability="image")
    with tempfile.TemporaryDirectory(prefix="axiom-image-") as tmp:
        job = jobs.prepare(args, folder, spec, Path(tmp))
        size = tuple(side * args.upscale for side in job.size)
        budget = job.budget(spec, args.upscale)
        label = (f"{key} ({job.family}), {job.size[0]}x{job.size[1]}, {job.options['steps']} steps, "
                 f"guidance {job.options['guidance']}, estimated memory {budget.describe()}")
        planner = Planner(args.power)
        if args.dry_run:
            _check_plan(planner.before_load(), job)
        _preview(outputs, size, label if args.dry_run else "")
        if args.dry_run:
            return
        with model_session("image", args.power, planner=planner) as plan:
            axiom_models.check_snapshot(folder, spec)
            _check_plan(plan, job)
            generate = job.renderer(folder, spec, args.prompt, args.count)

            def render(seed):
                if seed != outputs[0][0]:
                    _check_plan(planner.before_load(), job)
                    axiom_models.check_snapshot(folder, spec)
                image = generate(seed)
                if job.source is not None or args.upscale > 1:
                    return pixels.finish(image, source=job.source, mask=job.mask, upscale=args.upscale)
                return image

            _save_batch(args, outputs, size, key, render)


def _parser():
    parser = argparse.ArgumentParser(prog="axiom image", description=__doc__, allow_abbrev=False)
    parser.add_argument("prompt", nargs="?", help="Describe the result. Omit only to upscale an existing image.")
    parser.add_argument("--model", help="Installed image model (default: saved image choice)")
    parser.add_argument("--output", type=Path, help="New PNG path. A batch adds -01, -02, etc. (default: local/images)")
    parser.add_argument("--seed", type=int, help="First seed, 0–4294967295 (default: random)")
    parser.add_argument("--count", type=int, default=1, help="Render 1–8 images sequentially with consecutive seeds")
    parser.add_argument("--steps", type=int, help="Override the model default, 1–100 denoising steps")
    parser.add_argument("--guidance", type=float, help="Override the guidance scale, 0–20")
    parser.add_argument("--negative-prompt", help="Exclude details with SD, SDXL or Z-Image base at guidance above 1")
    for dimension in ("width", "height"):
        parser.add_argument(f"--{dimension}", type=int, help="Canvas pixels, 256–1024 in steps of 16 (default: input or 512)")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs, memory estimates and output paths without inference")
    add_power_option(parser)
    editing = parser.add_argument_group("editing")
    mode = editing.add_mutually_exclusive_group()
    mode.add_argument("--input", type=Path, help="Local PNG, JPEG or WebP for image-to-image or resizing")
    mode.add_argument("--reference", action="append", type=Path, default=[], help="Klein reference, up to twice")
    region = editing.add_mutually_exclusive_group()
    region.add_argument("--mask", type=Path, help="Same size as input. White edits, black protects and gray blends")
    region.add_argument("--outpaint", action="store_true", help="Center input on a larger canvas and fill the margins")
    editing.add_argument("--strength", type=float, help="Denoising fraction above 0 to 1. Higher changes more.")
    editing.add_argument("--upscale", type=int, choices=(1, 2, 4), default=1, help="Lanczos enlargement after editing")
    editing.add_argument("--lora", type=Path, help="Single local .safetensors adapter, up to 256 MiB")
    editing.add_argument("--lora-scale", type=float, help="Adapter strength above 0 to 2 (default: 1)")
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        jobs.validate(args)
    except ValueError as error:
        parser.error(str(error))
    try:
        _run(args)
    except KeyboardInterrupt:
        print("Image operation interrupted.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Image generation failed. {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
