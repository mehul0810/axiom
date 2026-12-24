"""Inspect a local image with an installed vision model in a short-lived process."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from axiom_resources import add_power_option, model_session

ROOT = Path(__file__).resolve().parent
VISION_PYTHON = ROOT / "local" / "vision-env" / "bin" / "python"


def _worker():
    """Only import the optional runtime in the isolated interpreter."""
    sys.path.insert(0, str(ROOT / "src"))
    from axiom.runtime.backend import configure_offline_env
    from axiom_models import check_snapshot

    configure_offline_env()
    request = json.load(sys.stdin)
    with model_session("vision", request.get("power", "balanced")) as plan:
        check_snapshot(request["model"], request)
        if plan.profile == "low":
            request["context"] = min(request["context"], 4096)
        _describe(request)


def _describe(request):
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import prepare_inputs, should_add_special_tokens

    model, processor = load(request["model"], local_files_only=True, trust_remote_code=False)
    prompt = apply_chat_template(processor, model.config, request["prompt"], num_images=1,
                                 enable_thinking=False)
    # The processor expands the image into tokens. Count and reuse that exact input.
    inputs = prepare_inputs(
        processor, images=[request["image"]], prompts=prompt,
        image_token_index=getattr(model.config, "image_token_index", None),
        add_special_tokens=should_add_special_tokens(model.config.model_type, processor),
    )
    if inputs["input_ids"].size + request["max_tokens"] > request["context"]:
        raise ValueError("Image, prompt and response exceed the selected model's context. "
                         "Use a smaller image or shorter prompt.")
    inputs["mask"] = inputs.pop("attention_mask", None)
    result = generate(model, processor, prompt, max_tokens=request["max_tokens"],
                      verbose=False, **inputs)
    print(result.text)


def inspect_image(image_path, prompt, model_id=None, max_tokens=256, timeout=120, *, power="balanced"):
    """Use a registry key or the configured vision default, never a remote repository."""
    from axiom_models import resolve_model_path

    target = Path(image_path)
    if not target.is_file() or target.is_symlink():
        return False, f"Image not found or unsupported symlink: {target}"
    if not prompt.strip():
        return False, "Enter a question about the image."
    if type(max_tokens) is not int or not 1 <= max_tokens <= 4096:
        return False, "--max-tokens must be between 1 and 4096."
    try:
        _, model_path, spec = resolve_model_path(model_id, capability="vision")
        request = {
            "model": str(Path(model_path).resolve(strict=True)),
            "_snapshot_id": spec.get("_snapshot_id"),
            "image": str(target.resolve(strict=True)),
            "prompt": prompt, "max_tokens": max_tokens, "context": spec["max_context"], "power": power,
        }
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        return False, str(error)
    python = os.environ.get("AXIOM_VISION_PYTHON") or (
        str(VISION_PYTHON) if VISION_PYTHON.is_file() else sys.executable
    )
    try:
        result = subprocess.run(
            [python, "-I", "-B", "-c", "import os, runpy, sys; sys.path.insert(0, os.path.dirname(sys.argv[1])); runpy.run_path(sys.argv[1])['_worker']()",
             str(Path(__file__).resolve())],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"Vision inspection timed out after {timeout}s."
    except OSError as error:
        return False, f"Could not launch vision subprocess: {error}"
    if result.returncode != 0:
        err = (result.stderr or result.stdout or "").strip()
        if "No module named 'mlx_vlm'" in err:
            return False, f"mlx-vlm is missing from {python}. See the vision setup in SETUP.md."
        return False, f"Vision inspection failed: {err.splitlines()[-1] if err else 'unknown error'}"
    if not result.stdout.strip():
        return False, "The vision model returned no response."
    return True, result.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("image", help="Local image file")
    parser.add_argument("prompt", help="Question about the image")
    parser.add_argument("--model", metavar="KEY", help="Installed vision model (default: configured vision model)")
    parser.add_argument("--max-tokens", type=int, default=256)
    add_power_option(parser)
    args = parser.parse_args()
    ok, result = inspect_image(args.image, args.prompt, model_id=args.model, max_tokens=args.max_tokens, power=args.power)
    if not ok:
        parser.exit(2, f"Axiom vision: {result}\n")
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
