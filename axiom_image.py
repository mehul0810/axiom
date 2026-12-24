"""Generate one PNG offline with an installed Apple Silicon image model."""

import argparse
import os
from pathlib import Path
import secrets
import sys
import tempfile

import axiom_models
import axiom_image_models as images
from axiom_memory import image_dimensions
import axiom_mflux
from axiom_resources import add_power_option, model_session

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


def _generate(folder, spec, args, seed):
    family = spec.get("family", "flux2-klein-4b")
    if spec.get("backend", "mflux") == "mflux":
        steps, guidance = axiom_mflux.defaults(family)
        if (family in ("flux2-klein-4b", "z-image-turbo") and args.guidance is not None
                and args.guidance != guidance):
            raise ValueError(f"{family} requires --guidance {guidance}. Omit the override to use its default.")
        model = axiom_mflux.load_model(folder, family, spec["bits"])
        return model.generate_image(prompt=args.prompt, seed=seed, width=args.width, height=args.height,
                                    num_inference_steps=args.steps or steps,
                                    guidance=guidance if args.guidance is None else args.guidance).image
    import axiom_diffusers

    turbo = spec["repo"].lower() == "stabilityai/sdxl-turbo"
    steps, guidance = (4, 0.0) if turbo else (25, 7.5 if family == "sd" else 5.0)
    return axiom_diffusers.generate(folder, family, args.prompt, seed=seed, width=args.width, height=args.height,
                                    steps=args.steps or steps,
                                    guidance=guidance if args.guidance is None else args.guidance)


def _save_png(image, target, size):
    from PIL import Image

    # Save the pixels directly so MFLUX does not embed the prompt in metadata.
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".png") as staged:
        image.save(staged, format="PNG")
        staged.flush()
        with Image.open(staged, formats=["PNG"]) as check:
            if check.size != size:
                raise ValueError(f"Expected a {size[0]}x{size[1]} PNG, got {check.size}.")
            # Decoding alone accepts a truncated file with a missing IEND chunk.
            check.verify()
        with Image.open(staged, formats=["PNG"]) as check:
            check.load()
        # Atomic create, including when another writer claimed the name during inference.
        os.link(staged.name, target)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="axiom image", description=__doc__, allow_abbrev=False)
    parser.add_argument("prompt", help="Image description. Token limits depend on the selected model.")
    parser.add_argument("--model", help="Installed image model, otherwise the image default")
    parser.add_argument("--output", help="New PNG path (default: local/images/axiom-<seed>.png)")
    parser.add_argument("--seed", type=int, help="0–4294967295 (default: random)")
    parser.add_argument("--steps", type=int, help="Override the model default, 1–100 denoising steps")
    parser.add_argument("--guidance", type=float, help="Override the guidance scale, 0–20")
    add_power_option(parser)
    for dimension in ("width", "height"):
        parser.add_argument(f"--{dimension}", type=int, default=512, help="256–1024, multiple of 16 (default: 512)")
    args = parser.parse_args(argv)
    if args.steps is not None and not 1 <= args.steps <= 100:
        parser.error("Choose 1 to 100 steps.")
    if args.guidance is not None and not 0 <= args.guidance <= 20:
        parser.error("Choose a guidance scale from 0 to 20.")
    if not args.prompt.strip() or len(args.prompt) > 4096:
        parser.error("Supply a nonblank prompt up to 4096 characters.")
    try:
        image_dimensions(args.width, args.height)
    except ValueError as error:
        parser.error(str(error))
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    if not 0 <= seed < 2**32:
        parser.error("Seed must be between 0 and 4294967295.")

    # The launcher gives image generation its own process and Python environment.
    # Set Hub flags before importing any optional runtime libraries.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    try:
        target = _destination(args.output, seed)
        key, folder, spec = axiom_models.resolve_model_path(args.model, capability="image")
        if args.output is None:
            IMAGES.mkdir(parents=True, exist_ok=True)
        with model_session("image", args.power) as plan:
            axiom_models.check_snapshot(folder, spec)
            if plan.profile == "low" and args.width * args.height > 512 * 512:
                raise ValueError(f"{plan.reason}. Choose at most 262144 pixels (e.g. 512x512) or retry later.")
            images.check_memory(spec.get("size", 0), args.width * args.height)
            image = _generate(folder, spec, args, seed)
            _save_png(image, target, (args.width, args.height))
    except KeyboardInterrupt:
        print("Image generation interrupted.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Image generation failed. {error}", file=sys.stderr)
        return 1
    print(f"Saved {target} ({key}, {args.width}x{args.height}, seed {seed})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
