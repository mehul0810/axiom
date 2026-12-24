"""Generate one PNG offline with an installed FLUX.2 Klein 4B checkpoint."""

import argparse
import os
from pathlib import Path
import secrets
import sys
import tempfile

import axiom_models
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
    if any(target.is_relative_to(root) for root in (axiom_models.LIBRARY, axiom_models.MODELS_DIR)):
        raise ValueError("Choose --output outside the installed model directories.")
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"{target} already exists. Choose a new --output.")
    return target


def _load_model(folder, bits):
    try:
        from mflux.callbacks.instances.memory_saver import MemorySaver
        from mflux.models.flux2.variants import Flux2Klein
    except ImportError as error:
        raise RuntimeError(f"Cannot load MFLUX. Check local/image-env and Metal access. {error}") from error

    # A local path keeps both weights and tokenizers on disk. The saved
    # checkpoint supplies its own quantization, without a conversion pass.
    model = Flux2Klein(model_path=str(folder.resolve(strict=True)))
    if model.bits != bits:
        raise ValueError(f"Expected a {bits}-bit checkpoint, found {model.bits!r}. Check the installation.")
    # This process handles exactly one seed. Evict each stage after use.
    model.callbacks.register(MemorySaver(model, keep_transformer=False))
    return model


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
    parser.add_argument("prompt", help="Image description. Klein reads up to 512 tokens including formatting.")
    parser.add_argument("--model", help="Installed image model, otherwise the image default")
    parser.add_argument("--output", help="New PNG path (default: local/images/axiom-<seed>.png)")
    parser.add_argument("--seed", type=int, help="0–4294967295 (default: random)")
    add_power_option(parser)
    for dimension in ("width", "height"):
        parser.add_argument(f"--{dimension}", type=int, default=512, help="256–1024, multiple of 16 (default: 512)")
    args = parser.parse_args(argv)
    if not args.prompt.strip() or len(args.prompt) > 4096:
        parser.error("Supply a nonblank prompt up to 4096 characters.")
    if any(not 256 <= n <= 1024 or n % 16 for n in (args.width, args.height)):
        parser.error("Width and height must be multiples of 16 from 256 to 1024.")
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    if not 0 <= seed < 2**32:
        parser.error("Seed must be between 0 and 4294967295.")

    # The launcher gives image generation its own process and Python environment.
    # Set Hub flags before importing any optional runtime libraries.
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    try:
        target = _destination(args.output, seed)
        key, folder, spec = axiom_models.resolve_model_path(args.model, capability="image")
        if args.output is None:
            IMAGES.mkdir(parents=True, exist_ok=True)
        with model_session("image", args.power) as plan:
            if plan.profile == "low" and args.width * args.height > 512 * 512:
                raise ValueError(f"{plan.reason}. Choose at most 262144 pixels (e.g. 512x512) or retry later.")
            model = _load_model(folder, spec["bits"])
            try:
                result = model.generate_image(prompt=args.prompt, seed=seed, width=args.width, height=args.height,
                                              num_inference_steps=4, guidance=1.0)
                _save_png(result.image, target, (args.width, args.height))
            finally:
                del model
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
