"""Lightweight execution-based evaluation runner for Axiom code & Blender tasks."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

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


def _run_cmd(cmd, timeout=20):
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return res.returncode == 0, (res.stdout + res.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, str(error)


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

        # 1. Python execution check
        py_file = tdir / "median.py"
        py_file.write_text(
            "def median(xs):\n"
            "    s = sorted(xs)\n"
            "    n = len(s)\n"
            "    m = n // 2\n"
            "    return s[m] if n % 2 else (s[m - 1] + s[m]) / 2\n"
            "assert median([3, 1, 2]) == 2\n"
            "assert median([4, 1, 3, 2]) == 2.5\n",
            encoding="utf-8",
        )
        ok, out = _run_cmd([sys.executable, "-B", str(py_file)])
        results.append(("python_exec", ok, out or "OK"))

        # 2. PHP / WordPress array-key vs null check (if php installed)
        php_bin = shutil.which("php")
        if php_bin:
            php_file = tdir / "wp_keys.php"
            php_file.write_text(
                "<?php\n"
                "$a = ['k' => null];\n"
                "if (!array_key_exists('k', $a) || array_key_exists('missing', $a)) { exit(1); }\n"
                "echo 'PHP_OK';\n",
                encoding="utf-8",
            )
            ok, out = _run_cmd([php_bin, str(php_file)])
            results.append(("php_exec", ok, out or "OK"))
        else:
            results.append(("php_exec", None, "php not installed (skipped)"))

        # 3. JS / Node check (if node installed)
        node_bin = shutil.which("node")
        if node_bin:
            js_file = tdir / "sort.js"
            js_file.write_text(
                "const out = [3, 1, 2].sort((a, b) => b - a);\n"
                "if (out.join(',') !== '3,2,1') process.exit(1);\n"
                "console.log('NODE_OK');\n",
                encoding="utf-8",
            )
            ok, out = _run_cmd([node_bin, str(js_file)])
            results.append(("node_exec", ok, out or "OK"))
        else:
            results.append(("node_exec", None, "node not installed (skipped)"))

        # 4. Headless Blender bpy check (when --blender is passed and Blender is installed)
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
