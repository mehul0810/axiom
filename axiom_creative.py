"""Closed-loop Blender render + optional MLX-VLM visual critique."""

from pathlib import Path
import sys

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from axiom.tools.checks import check_python_file, run_blender_script
from axiom_vision import inspect_image


def render_and_inspect(
    script_path,
    preview_path,
    critique_prompt="Describe any geometry, material, seam, or lighting issues that reduce realism.",
    blender_runner=run_blender_script,
    syntax_checker=check_python_file,
    vision_fn=inspect_image,
):
    """Verify syntax, run headless Blender to render a preview PNG, and critique it visually."""
    ok, msg = syntax_checker(script_path)
    if not ok:
        return {"ok": False, "stage": "syntax", "detail": msg}
    ok, msg = blender_runner(script_path)
    if not ok:
        return {"ok": False, "stage": "blender", "detail": msg}
    preview = Path(preview_path)
    if not preview.is_file():
        return {"ok": False, "stage": "preview_missing", "detail": f"Expected render not found: {preview}"}
    ok, critique = vision_fn(preview, critique_prompt)
    return {
        "ok": ok,
        "stage": "vision" if not ok else "complete",
        "preview": str(preview),
        "detail": critique,
    }
