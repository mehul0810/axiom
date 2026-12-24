"""Single shared implementation of Python syntax checks and headless Blender execution."""

import os
from pathlib import Path
import py_compile
import shutil
import subprocess


def find_blender():
    """Locate Blender binary on PATH or standard macOS app bundle."""
    found = shutil.which("blender")
    if found:
        return found
    mac_app = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    if mac_app.is_file() and os.access(mac_app, os.X_OK):
        return str(mac_app)
    return None


def check_python_file(path):
    """Compile a Python file without executing it or writing bytecode."""
    target = Path(path)
    try:
        py_compile.compile(str(target), doraise=True)
        return True, f"Syntax OK: {target}"
    except py_compile.PyCompileError as error:
        return False, f"Syntax error: {error.msg}"
    except OSError as error:
        return False, f"Could not check {target}: {error}"


def run_blender_script(path, timeout=60):
    """Run a saved Python script in headless Blender with no shell."""
    target = Path(path)
    blender = find_blender()
    if not blender:
        return False, "Blender was not found (checked PATH and /Applications/Blender.app)."
    if not target.is_file():
        return False, f"Script not found: {target}"
    cmd = [blender, "--background", "--python", str(target), "--python-exit-code", "1"]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"Blender timed out after {timeout} seconds."
    except OSError as error:
        return False, f"Could not launch Blender: {error}"
    output = (result.stderr or "") + ("\n" + result.stdout if result.stdout else "")
    tail = "\n".join(output.strip().splitlines()[-25:])
    if result.returncode == 0:
        return True, f"Blender OK ({target})." + (f"\n{tail}" if tail else "")
    return False, f"Blender failed (exit {result.returncode})." + (f"\n{tail}" if tail else "")


def build_sandbox_cmd(cmd, writable_root):
    """Wrap a command in macOS sandbox-exec (blocks network, restricts writes)."""
    sandbox = shutil.which("sandbox-exec")
    if not sandbox:
        return list(cmd)
    resolved = str(Path(writable_root).resolve()).replace('"', '\"')
    profile = (
        "(version 1)"
        "(allow default)"
        "(deny network*)"
        "(deny file-write*)"
        f'(allow file-write* (subpath "{resolved}") (subpath "/tmp") (subpath "/private/tmp"))'
    )
    return [sandbox, "-p", profile, *cmd]
