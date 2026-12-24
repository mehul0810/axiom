"""Closed-loop Blender render + optional MLX-VLM visual critique."""

from pathlib import Path
import sys
import tempfile

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from axiom.tools.checks import check_python_file, run_blender_script
from axiom_vision import inspect_image


def _preview_version(path):
    if path.is_symlink() or not path.is_file():
        return None
    meta = path.stat()
    return (meta.st_dev, meta.st_ino, meta.st_size, meta.st_mtime_ns) if meta.st_size else None


def render_and_inspect(
    script_path,
    preview_path,
    critique_prompt="Describe any geometry, material, seam, or lighting issues that reduce realism.",
    blender_runner=None,
    syntax_checker=check_python_file,
    vision_fn=inspect_image,
):
    """Verify syntax, run headless Blender to render a preview PNG, and critique it visually."""
    ok, msg = syntax_checker(script_path)
    if not ok:
        return {"ok": False, "stage": "syntax", "detail": msg}
    preview = Path(preview_path)
    if (preview.is_symlink() or (preview.exists() and not preview.is_file())
            or preview.resolve() == Path(script_path).resolve()):
        return {"ok": False, "stage": "preview_invalid", "detail": "Choose a separate, regular preview file."}
    if blender_runner is None or blender_runner is run_blender_script:
        # Inspect this iteration's private output before publishing it. Another
        # run may write the shared destination at any time.
        preview.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=preview.parent) as directory:
            fresh = Path(directory) / "preview.png"
            ok, msg = run_blender_script(script_path, preview_path=fresh)
            if not ok:
                return {"ok": False, "stage": "blender", "detail": msg}
            if _preview_version(fresh) is None:
                return {"ok": False, "stage": "preview_missing",
                        "detail": "Blender did not write a preview. Render to AXIOM_PREVIEW_PATH."}
            ok, critique = vision_fn(fresh, critique_prompt)
            fresh.replace(preview)
    else:
        # Existing custom runners accept only the script and write to a fixed path.
        before = _preview_version(preview)
        ok, msg = blender_runner(script_path)
        if not ok:
            return {"ok": False, "stage": "blender", "detail": msg}
        after = _preview_version(preview)
        if after is None:
            return {"ok": False, "stage": "preview_missing", "detail": f"Expected render not found: {preview}"}
        if before == after:
            return {"ok": False, "stage": "preview_stale", "detail": f"Blender did not update {preview}"}
        ok, critique = vision_fn(preview, critique_prompt)
    return {
        "ok": ok,
        "stage": "vision" if not ok else "complete",
        "preview": str(preview),
        "detail": critique,
    }


def refine_loop(
    script_path,
    preview_path,
    fixer_fn,
    max_iterations=3,
    critique_prompt="Describe any geometry, material, seam, or lighting issues. Reply OK if photorealistic.",
    blender_runner=None,
    syntax_checker=check_python_file,
    vision_fn=inspect_image,
):
    """Iteratively render, visually critique, and patch a Blender script."""
    target = Path(script_path)
    if max_iterations < 1:
        raise ValueError("At least one iteration is required.")
    history = []
    for step in range(1, max_iterations + 1):
        res = render_and_inspect(
            target, preview_path,
            critique_prompt=critique_prompt,
            blender_runner=blender_runner,
            syntax_checker=syntax_checker,
            vision_fn=vision_fn,
        )
        history.append({"iteration": step, **res})
        if res["ok"] and res["detail"].strip().upper().split()[:1] == ["OK"]:
            return {"ok": True, "iterations": step, "history": history, "final": res}
        if step == max_iterations or fixer_fn is None:
            break
        updated = fixer_fn(target.read_text(encoding="utf-8"), res["detail"], res["stage"])
        if not updated:
            break
        target.write_text(updated, encoding="utf-8")
    return {"ok": False, "iterations": len(history), "history": history, "final": history[-1]}
