"""Shared syntax checks and isolated execution of generated code."""

import os
from pathlib import Path
import selectors
import shutil
import subprocess
import tempfile
import time


def find_blender():
    """Locate Blender binary on PATH or standard macOS app bundle."""
    found = shutil.which("blender")
    if found:
        return found
    mac_app = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    if mac_app.is_file() and os.access(mac_app, os.X_OK):
        return str(mac_app)
    return None


def build_sandbox_cmd(cmd, writable_root, require_sandbox=True):
    """Apply the macOS profile. Generated programs always require the sandbox."""
    sandbox = shutil.which("sandbox-exec", path="/usr/bin")
    if not sandbox:
        if require_sandbox:
            raise RuntimeError("Execution refused. macOS sandbox-exec is required.")
        return list(cmd)
    # Pass paths as data. dyld needs the root directory itself. Match the explicit
    # file-read-data denial with the same operation for the work directory.
    profile = """
        (version 1)
        (allow default)
        (deny network* process-fork signal)
        (deny file-write* file-read-data)
        (allow file-read-data (literal "/") (subpath "/System")
            (subpath "/usr/lib") (subpath "/usr/share") (subpath "/usr/local/lib")
            (subpath "/Applications") (subpath "/Library/Frameworks")
            (subpath "/Library/Developer") (subpath "/Library/Apple")
            (subpath "/opt/homebrew/Cellar") (subpath "/opt/homebrew/lib")
            (subpath "/private/var/db/timezone") (literal "/private/etc/localtime")
            (literal "/dev/random") (literal "/dev/urandom") (literal "/dev/zero")
            (literal (param "EXECUTABLE")))
        (allow file-read-data file-write* (subpath (param "WORK")) (literal "/dev/null"))
    """
    return [sandbox, "-D", f"WORK={Path(writable_root).resolve()}",
            "-D", f"EXECUTABLE={Path(cmd[0]).resolve()}", "-p", profile, *cmd]


def run_isolated(cmd, directory, timeout, *, preview=None):
    """Run a generated program in its own directory. Bound output before decoding."""
    root = Path(directory).resolve(strict=True)
    wrapped = build_sandbox_cmd(cmd, root, require_sandbox=True)
    env = {"HOME": str(root), "TMPDIR": str(root), "PATH": "/usr/bin:/bin", "LANG": "en_US.UTF-8"}
    if preview is not None:
        env["AXIOM_PREVIEW_PATH"] = str(preview)
        env["BLENDER_USER_RESOURCES"] = str(root / "blender")
    deadline = time.monotonic() + timeout
    output = bytearray()
    with subprocess.Popen(wrapped, cwd=root, env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          start_new_session=True) as proc:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise subprocess.TimeoutExpired(cmd, timeout)
                    chunk = os.read(proc.stdout.fileno(), 8192)
                    if not chunk:
                        break
                    output.extend(chunk)
                    if len(output) > 256 * 1024:
                        raise RuntimeError("Stopped after 256 KiB of output.")
            code = proc.wait(timeout=max(0, deadline - time.monotonic()))
        finally:
            if proc.poll() is None:
                proc.kill()
    return subprocess.CompletedProcess(cmd, code, output.decode("utf-8", "replace"))


def check_python_file(path):
    """Compile a Python file in memory without executing it or writing bytecode."""
    target = Path(path)
    try:
        source = target.read_bytes()
        compile(source, str(target), "exec")
        return True, f"Syntax OK: {target}"
    except SyntaxError as error:
        return False, f"Syntax error in {target}:{error.lineno}: {error.msg}"
    except OSError as error:
        return False, f"Could not check {target}: {error}"


def _render_files(root):
    """Only copy a bounded set of regular assets after the child exits."""
    files = []
    size = 0
    for path in root.rglob("*"):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".exr", ".blend", ".glb", ".obj"}:
            continue
        if path.is_symlink() or not path.is_file() or path.resolve() != path:
            continue
        info = path.stat()
        if info.st_nlink != 1 or not info.st_size:
            continue
        size += info.st_size
        if len(files) >= 128 or size > 512 * 1024 * 1024:
            raise RuntimeError("Render export exceeds 128 files or 512 MiB.")
        files.append(path)
    return files


def run_blender_script(path, timeout=60, sandboxed=True, *, preview_path=None, project_root=None):
    """Run a copied script in a private sandbox. Export only regular render files."""
    if not sandboxed:
        return False, "Execution refused. Blender requires a sandbox."
    target = Path(path)
    blender = find_blender()
    if not blender:
        return False, "Blender was not found (checked PATH and /Applications/Blender.app)."
    if target.is_symlink() or not target.is_file():
        return False, f"Expected a regular script file: {target}"
    try:
        with tempfile.TemporaryDirectory(prefix="axiom-blender-") as tmp:
            root = Path(tmp).resolve()
            (root / "local").mkdir()
            script = root / "scene.py"
            shutil.copyfile(target, script)
            preview = root / "local" / "preview.png"
            result = run_isolated(
                [blender, "--background", "--factory-startup", "--disable-autoexec",
                 "--python-exit-code", "1", "--python", str(script)],
                root, timeout, preview=preview,
            )
            tail = "\n".join(result.stdout.strip().splitlines()[-25:])[-4000:]
            if result.returncode:
                return False, f"Blender failed (exit {result.returncode}).\n{tail}"
            files = _render_files(root)
            if preview_path is not None and preview in files:
                with Path(preview_path).open("xb") as dst, preview.open("rb") as src:
                    shutil.copyfileobj(src, dst)
                files.remove(preview)
            summary = []
            if files:
                output = Path(tempfile.mkdtemp(prefix="render-", dir=target.resolve().parent))
                for file in files:
                    dest = output / file.relative_to(root)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file, dest)
                display = output.relative_to(Path(project_root).resolve()) if project_root else output
                if preview in files:
                    summary.append(f"Preview: {display / preview.relative_to(root)}")
                summary.append(f"Render outputs: {display}")
            if project_root is not None and preview not in files:
                summary.insert(0, "No preview was produced in this run.")
            # Keep verified paths ahead of the potentially truncated script log.
            summary.extend([f"Blender OK ({target}).", tail])
            return True, "\n".join(summary)
    except subprocess.TimeoutExpired:
        return False, f"Blender timed out after {timeout} seconds."
    except (OSError, RuntimeError) as error:
        return False, f"Could not run Blender: {error}"
