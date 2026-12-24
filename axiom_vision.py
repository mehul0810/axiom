"""On-demand isolated MLX-VLM image inspection (0 MB resident when idle)."""

from pathlib import Path
import subprocess
import sys

DEFAULT_VLM = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"


def inspect_image(image_path, prompt, model_id=DEFAULT_VLM, max_tokens=256, timeout=120):
    """Inspect a local image via mlx_vlm in a short-lived subprocess."""
    target = Path(image_path)
    if not target.is_file() or target.is_symlink():
        return False, f"Image not found or unsupported symlink: {target}"
    code = (
        "import sys; "
        "from mlx_vlm import load, generate; "
        "from mlx_vlm.utils import load_config; "
        "m, p = load(sys.argv[1]); "
        "out = generate(m, p, sys.argv[3], image=sys.argv[2], max_tokens=int(sys.argv[4]), verbose=False); "
        "print(out)"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-c", code, model_id, str(target), prompt, str(max_tokens)],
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
            return False, "mlx-vlm is not installed in local/qwen-env. Install with: local/qwen-env/bin/python -m pip install mlx-vlm"
        return False, f"Vision inspection failed: {err.splitlines()[-1] if err else 'unknown error'}"
    return True, result.stdout.strip()
