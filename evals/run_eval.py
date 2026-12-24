"""Lightweight execution-based evaluation runner for Axiom code & Blender tasks."""

import argparse
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from axiom.tools.checks import check_python_file, find_blender, run_blender_script

SELF_CHECK_CASES = [
    ("valid_python", "def add(a, b):\n    return a + b\nassert add(2, 3) == 5\n", True),
    ("invalid_python", "def broken(\n", False),
]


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
    blender = find_blender()
    print(f"Blender detected: {blender or 'no (skipped headless check)'}")
    print(f"Self-check: {passed}/{len(SELF_CHECK_CASES)} passed")
    return 0 if passed == len(SELF_CHECK_CASES) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true", help="Verify eval harness without loading a model")
    parser.add_argument("--script", help="Validate a generated Python or Blender script")
    parser.add_argument("--blender", action="store_true", help="Execute --script in headless Blender")
    args = parser.parse_args()

    if args.self_check:
        return run_self_check()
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
