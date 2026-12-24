"""Lightweight execution-based evaluation runner for Axiom code & Blender tasks."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from evals.model_bench import TASKS, _run_task
from axiom.tools.checks import check_python_file, find_blender, run_blender_script

SELF_CHECK_CASES = [
    ("valid_python", "def add(a, b):\n    return a + b\nassert add(2, 3) == 5\n", True),
    ("invalid_python", "def broken(\n", False),
]

BLENDER_SMOKE_SCRIPT = """import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.036, segments=32, ring_count=16)
ball = bpy.context.active_object
assert ball is not None
mod = ball.modifiers.new("Seam", type="DISPLACE")
mod.direction = "NORMAL"
mod.strength = 0.002
mat = bpy.data.materials.new("Leather")
mat.use_nodes = True
bsdf = mat.node_tree.nodes.get("Principled BSDF") or mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
bsdf.inputs["Base Color"].default_value = (0.45, 0.04, 0.04, 1.0)
bsdf.inputs["Roughness"].default_value = 0.35
ball.data.materials.append(mat)
print("BLENDER_EVAL_OK")
"""


# Handwritten solutions exercise the same sandbox and assertions as --bench.
SMOKE_SOLUTIONS = {
    "py_median": ("python_exec", "from statistics import median"),
    "py_flatten": ("python_flatten", """
def flatten(items):
    return [v for item in items for v in (flatten(item) if isinstance(item, list) else [item])]
"""),
    "php_array_key": ("php_exec", """<?php
function has_key(array $a, string $k): bool {
    return array_key_exists($k, $a);
}
?>"""),
    "js_sort_desc": ("node_exec", "function sortDesc(nums) { return [...nums].sort((a,b) => b-a); }"),
}


def run_self_check():
    passed = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, source, expect_ok in SELF_CHECK_CASES:
            path = Path(tmp) / f"{name}.py"
            path.write_text(source, encoding="utf-8")
            ok, msg = check_python_file(path)
            status = "PASS" if ok == expect_ok else "FAIL"
            print(f"[{status}] {name}: {msg}")
            if ok == expect_ok:
                passed += 1
    print(f"Blender detected: {find_blender() or 'no (skipped headless check)'}")
    print(f"Self-check: {passed}/{len(SELF_CHECK_CASES)} passed")
    return 0 if passed == len(SELF_CHECK_CASES) else 1


def run_suite(include_blender=False):
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)

        for task in TASKS:
            name, source = SMOKE_SOLUTIONS[task["id"]]
            try:
                res = _run_task(task, source, tmp)
            except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as error:
                results.append((name, False, str(error)))
                continue
            if res is None:
                results.append((name, None, f"{task['lang']} runtime missing"))
            else:
                ok = res.returncode == 0
                detail = "OK" if ok else (res.stdout.strip() or f"exit {res.returncode}")
                results.append((name, ok, detail))

        if include_blender and find_blender():
            bl_file = tdir / "cricket_ball_smoke.py"
            bl_file.write_text(BLENDER_SMOKE_SCRIPT, encoding="utf-8")
            ok, out = run_blender_script(bl_file, timeout=60)
            ok = ok and "BLENDER_EVAL_OK" in out
            results.append(("blender_bpy_exec", ok, "BLENDER_EVAL_OK" if ok else out))
        elif include_blender:
            results.append(("blender_bpy_exec", None, "Blender not installed (skipped)"))

    failed = 0
    for name, ok, detail in results:
        tag = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
        print(f"[{tag}] {name}: {detail.splitlines()[-1] if detail else ''}")
        if ok is False:
            failed += 1
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true", help="Verify eval harness without loading a model")
    parser.add_argument("--run-suite", action="store_true", help="Run real multi-language execution smoke suite")
    parser.add_argument("--script", help="Validate a generated Python or Blender script")
    parser.add_argument("--blender", action="store_true", help="Also run headless Blender checks")
    args = parser.parse_args()

    if args.self_check:
        return run_self_check()
    if args.run_suite:
        return run_suite(include_blender=args.blender)
    if args.script:
        ok, msg = check_python_file(args.script)
        print(msg)
        if not ok:
            return 1
        if args.blender:
            ok, msg = run_blender_script(args.script)
            print(msg)
            return 0 if ok else 1
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
