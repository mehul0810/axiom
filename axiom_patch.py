"""Save, inspect, apply and undo exact local edits without loading a model."""

import argparse
import difflib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import stat
import subprocess
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from axiom.tools.safety import ROLE_MARKERS, SKIP_DIRS, safe_target

STORE = ROOT / "local" / "proposals"
MAX_FILE_BYTES = 12000
MAX_EDITS = 5
MAX_PROPOSAL_BYTES = 1024 * 1024
TEXT_SUFFIXES = {".py", ".php", ".md", ".toml", ".yaml", ".yml", ".json", ".js", ".ts", ".tsx", ".jsx", ".swift", ".sh", ".txt", ".html", ".css", ".xml", ".ini", ".cfg", ".rs", ".go", ".java", ".c", ".h", ".cpp", ".sql"}


def target_file(root, name, *, limit=MAX_FILE_BYTES):
    root = Path(root).resolve(strict=True)
    if any(part.lower() == ".git" for part in root.parts):
        raise ValueError("Project root cannot be inside .git.")
    relative = Path(name)
    if relative.is_absolute() or not relative.parts or any(p == ".." or p.lower() == ".git" for p in relative.parts):
        raise ValueError("Target must be a relative file path inside the project, outside .git.")
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("Symlink targets and directories are not supported.")
    if not current.is_file():
        raise ValueError("Target must be an existing regular file.")
    with current.open("rb") as source:
        raw = source.read(limit + 1)
    if len(raw) > limit or b'\0' in raw:
        raise ValueError(f"Target must be UTF-8 text up to {limit} bytes.")
    try:
        original = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("Target must be UTF-8 text.") from error
    return root, current, raw, original


def target_version(path):
    info = path.lstat()
    return info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_mode


def check_target(root, target, expected, version):
    """Refuse to certify or replace different bytes or an identically rewritten file."""
    name = target.relative_to(root)
    try:
        _, checked, current, _ = target_file(root, name, limit=len(expected))
        if checked == target and current == expected and target_version(target) == version:
            return
    except (OSError, ValueError):
        pass
    raise ValueError(f"{name} changed or became unreadable. Stopping without further edits.")


def safe_text(text):
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200b-\u200f\u2028-\u202e\u2066-\u2069]", "�", text)


def run_test(root, args, timeout=60, capture=False):
    print("Running user-supplied test (without a shell):", safe_text(shlex.join(args)), flush=True)
    try:
        proc = subprocess.Popen(args, cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, start_new_session=True)
        captured = bytearray()
        def drain():
            with proc.stdout:
                while True:
                    chunk = proc.stdout.read(4096)
                    if not chunk:
                        break
                    captured.extend(chunk[:max(0, 16001 - len(captured))])
        reader = threading.Thread(target=drain, daemon=True)
        try:
            reader.start()
            try:
                result = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                print(f"Test timed out after {timeout} seconds.")
                result = 124
            reader.join(timeout=1)
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
        output_text = safe_text(bytes(captured[:16000]).decode("utf-8", "replace"))
        print(output_text, end="\n")
        if len(captured) > 16000:
            print("[Test output truncated]")
        return (result, output_text) if capture else result
    except OSError as error:
        print(f"Could not run test: {error}", file=sys.stderr)
        return 127


class PatchCommitError(RuntimeError):
    pass


def add_patch_options(parser):
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--apply", action="store_true", help="Generate and immediately apply a fresh change")
    actions.add_argument("--save-proposal", action="store_true",
                         help="Keep a private local copy of both file versions for review, apply and undo")
    parser.add_argument("--test", action="append", help="Run a test after applying, without a shell (up to five)")


def parse_tests(commands):
    if not commands:
        return None
    if len(commands) > 5:
        raise ValueError("Specify up to five test commands.")
    return validate_tests([shlex.split(command) for command in commands])


def validate_tests(tests):
    """Accept the agent's original single argv as well as multiple explicit commands."""
    if not isinstance(tests, (tuple, list)) or not tests:
        raise ValueError("Test command is empty.")
    if isinstance(tests[0], str):
        tests = [tests]
    if len(tests) > 5:
        raise ValueError("Specify up to five test commands.")
    for argv in tests:
        if (not isinstance(argv, (tuple, list)) or not argv or not argv[0]
                or any(not isinstance(arg, str) or "\0" in arg for arg in argv)):
            raise ValueError("Test command is empty or invalid.")
    return tests


def check_targets(root, expected, versions):
    for target, data in expected.items():
        try:
            check_target(root, target, data, versions[target])
        except ValueError as error:
            # The agent may retry model validation errors, but never a changed applied file.
            raise PatchCommitError(str(error)) from error


def run_checks(root, tests, runner=None, *, expected, versions):
    if runner is None:
        runner = run_test
    check_targets(root, expected, versions)
    for command in tests or ():
        result = runner(root, command, capture=True)
        check_targets(root, expected, versions)
        code, output = result if isinstance(result, tuple) else (result, "")
        if code:
            return code, output
    return 0, ""


def can_repair(status):
    """Timeouts, launch failures and signal exits are not coding failures."""
    return 1 <= status < 124


def _reviewable(text):
    visible = text.replace("\r\n", "").replace("\n", "").replace("\t", "")
    if not visible.isprintable():
        raise ValueError("Cannot display this change safely. Remove control or invisible characters.")
    return text


def render_diff(root, originals, changed):
    lines = []
    for path, data in changed.items():
        name = path.relative_to(root).as_posix()
        if not name.isprintable():
            raise ValueError("Cannot display this target path safely.")
        before = originals[path]
        diff = difflib.unified_diff(
            _reviewable((before or b"").decode()).splitlines(keepends=True),
            _reviewable(data.decode()).splitlines(keepends=True),
            fromfile="/dev/null" if before is None else name, tofile=name)
        for line in diff:
            lines.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    # Double a literal marker so it cannot look like a CRLF line ending.
    return "".join(lines).replace("␍", "␍␍").replace("\r\n", "␍\n")


def _proposal_path(root, name, *, create):
    if (not isinstance(name, str) or not name or len(name) > 1024 or not name.isprintable()
            or Path(name).as_posix() != name or len(Path(name).parts) > 32
            or any(marker in name for marker in ROLE_MARKERS)):
        raise ValueError("Invalid proposal path.")
    path = safe_target(root, name)
    parts = Path(name).parts
    if not parts or any(part.strip() != part or part.casefold() in SKIP_DIRS for part in parts):
        raise ValueError("Proposal path is in an excluded directory.")
    if create and (path.suffix.lower() not in TEXT_SUFFIXES or any(part.startswith(".") for part in parts)):
        raise ValueError("New files must be visible text source or documentation files.")
    return path


def new_target(root, name):
    path = _proposal_path(root, name, create=True)
    if path.exists():
        raise ValueError(f"{name} already exists. Read it and provide an exact edit.")
    return path


def _check_source(root, path, data, mode):
    name = path.relative_to(root).as_posix()
    if data is None:
        new_target(root, name)
        return
    _, checked, current, _ = target_file(root, name, limit=max(MAX_FILE_BYTES, len(data)))
    if checked != path or current != data or stat.S_IMODE(path.stat().st_mode) != mode:
        raise ValueError(f"{name} changed. The patch was cancelled.")


def _replace(path, before, after, staged):
    if after is None:
        # Preserve a created file's identity until undo succeeds, so failure can be retried.
        os.replace(path, staged)
    elif before is None:
        os.link(staged, path)  # Atomic create. Never replace a file that appeared after review.
    else:
        os.replace(staged, path)


def _stage(path, data, mode, temps):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".axiom-", delete=False) as output:
        temp = Path(output.name)
        temps.append(temp)
        if data is not None:
            output.write(data)
    os.chmod(temp, mode)
    return temp


def _remove_empty(directories):
    for directory in reversed(directories):
        try:
            directory.rmdir()
        except OSError:
            pass  # Preserve directories another writer has started using.


def commit_edits(root, originals, changed, *, modes=None, confirm=None):
    """Validate the entire patch before writing, then recheck each target and roll back on failure."""
    root = Path(root).resolve(strict=True)
    if modes is None:
        modes = {path: stat.S_IMODE(path.stat().st_mode) for path in originals}
    temps, directories, replaced = [], [], []
    complete = False
    try:
        for path, data in originals.items():
            _check_source(root, path, data, modes[path])
        for path, data in originals.items():
            if data is None:
                parent = root
                for part in path.parent.relative_to(root).parts:
                    parent = parent / part
                    if parent.is_symlink():
                        raise ValueError("A new directory was replaced with a link.")
                    if not parent.exists():
                        parent.mkdir(mode=0o700)
                        directories.append(parent)
        staged = {path: _stage(path, data, modes[path], temps) for path, data in changed.items()}
        for path, data in changed.items():
            _check_source(root, path, originals[path], modes[path])
            _replace(path, originals[path], data, staged[path])
            replaced.append(path)
        if confirm:
            confirm(directories)
        complete = True
    except BaseException as error:
        failures = []
        for path in reversed(replaced):
            try:
                _check_source(root, path, changed[path], modes[path])
                temp = staged[path] if changed[path] is None else _stage(path, originals[path], modes[path], temps)
                _replace(path, changed[path], originals[path], temp)
            except (ValueError, OSError) as failure:
                failures.append(f"{path.relative_to(root)}: {failure}")
        if failures:
            raise PatchCommitError("Rollback was incomplete: " + "; ".join(failures)) from error
        raise
    finally:
        for temp in temps:
            temp.unlink(missing_ok=True)
        if not complete:
            _remove_empty(directories)


def _identity(path):
    meta = path.stat()
    return [meta.st_dev, meta.st_ino]


def _store(*, create=False):
    if STORE.resolve() != STORE:
        raise ValueError("The proposal store cannot use a symlink.")
    if create:
        STORE.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = STORE.stat()
    if not STORE.is_dir() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("The proposal store must be a private directory owned by this user.")
    return STORE


def _private_file(path, *, create=False):
    flags = os.O_NOFOLLOW | os.O_NONBLOCK | (os.O_CREAT | os.O_RDWR if create else os.O_RDONLY)
    fd = os.open(path, flags, 0o600)
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
            or info.st_nlink != 1 or info.st_mode & 0o077):
        os.close(fd)
        raise ValueError("Expected a private, regular proposal file.")
    return os.fdopen(fd, "r+b" if create else "rb")


def _read(path):
    with _private_file(path) as stream:
        data = stream.read(MAX_PROPOSAL_BYTES + 1)
    if len(data) > MAX_PROPOSAL_BYTES:
        raise ValueError("Oversized proposal.")
    return data


def _publish(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent) as stream:
        stream.write(data)
        stream.flush()
        os.link(stream.name, path)


def _decode(root, raw):
    record = json.loads(raw)
    if (not isinstance(record, dict) or record.get("version") != 1 or record.get("root") != str(root)
            or record.get("project") != _identity(root) or not root.is_dir()
            or not str(root).isprintable() or any(part.casefold() == ".git" for part in root.parts)):
        raise ValueError("This proposal does not belong to the current project.")
    files = record.get("files")
    if not isinstance(files, list) or not 1 <= len(files) <= MAX_EDITS:
        raise ValueError("Invalid proposal file count.")
    originals, changed, modes = {}, {}, {}
    for entry in files:
        if not isinstance(entry, dict) or set(entry) != {"path", "mode", "before", "after"}:
            raise ValueError("Invalid proposal entry.")
        old, new, mode = entry["before"], entry["after"], entry["mode"]
        path = _proposal_path(root, entry["path"], create=old is None)
        if (path in originals or type(mode) is not int or not 0 <= mode <= 0o777
                or (old is not None and (not isinstance(old, str) or len(old.encode()) > MAX_FILE_BYTES or "\0" in old))
                or (old is None and mode != 0o600)
                or not isinstance(new, str) or "\0" in new or not new.strip() or old == new
                or len(new.encode()) > 2 * MAX_FILE_BYTES):
            raise ValueError("Invalid or duplicated proposal target.")
        if path.exists() and path.stat().st_nlink != 1:
            raise ValueError("Proposals cannot edit hard-linked targets.")
        originals[path] = None if old is None else _reviewable(old).encode()
        changed[path] = _reviewable(new).encode()
        modes[path] = mode
    return originals, changed, modes


def _command(action, root, digest):
    executable = "./axiom" if Path.cwd() == ROOT else str(ROOT / "axiom")
    return shlex.join([executable, "patch", action, str(root), digest])


def save_proposal(root, originals, changed):
    files = []
    for path, data in changed.items():
        before = originals[path]
        mode = 0o600 if before is None else stat.S_IMODE(path.stat().st_mode)
        _check_source(root, path, before, mode)
        files.append(dict(path=path.relative_to(root).as_posix(), mode=mode,
                          before=None if before is None else before.decode(), after=data.decode()))
    raw = json.dumps(dict(version=1, root=str(root), project=_identity(root), files=files)).encode()
    _decode(root, raw)
    digest = hashlib.sha256(raw).hexdigest()
    path = _store(create=True) / f"{digest}.json"
    try:
        _publish(path, raw)
    except FileExistsError:
        if _read(path) != raw:
            raise ValueError("An existing proposal copy failed verification. No files were replaced.")
    print(f"Proposal: {digest}")
    print(f"Saved both versions locally in {path}. Project files unchanged.")
    print("Apply this exact change:", _command("apply", root, digest))
    return digest


def _change(root, digest, undo, originals, changed, modes):
    receipt = STORE / f"{digest}.applied"
    created = [path for path, before in originals.items() if before is None]
    if undo:
        if not receipt.exists():
            raise ValueError("No application of this proposal to undo.")
        state = json.loads(_read(receipt))
        if not isinstance(state, dict) or state.get("created") != [_identity(path) for path in created]:
            raise ValueError("A new file has been replaced. Undo cancelled.")
        parents = {d for path in created for d in path.parents if root in d.parents}
        directories = sorted((d for d in parents if d.is_dir() and state.get(str(d)) == _identity(d)),
                             key=lambda d: len(d.parts))
        commit_edits(root, changed, originals, modes=modes, confirm=lambda _: receipt.unlink())
        _remove_empty(directories)
        return
    if receipt.exists() or receipt.is_symlink():
        raise ValueError("Proposal already applied. Review current files before using undo. "
                         "If you restored all originals externally, use patch reconcile.")

    def confirm(directories):
        state = {str(d): _identity(d) for d in directories}
        state["created"] = [_identity(path) for path in created]
        _publish(receipt, json.dumps(state).encode())

    commit_edits(root, originals, changed, modes=modes, confirm=confirm)


def _reconcile(root, digest, originals, modes):
    """Forget only the application receipt after a complete external revert."""
    receipt = STORE / f"{digest}.applied"
    if not receipt.exists():
        raise ValueError("No application of this proposal to reconcile.")
    state = json.loads(_read(receipt))
    created = state.get("created") if isinstance(state, dict) else None
    if (not isinstance(created, list) or len(created) != sum(data is None for data in originals.values())
            or any(not isinstance(entry, list) or len(entry) != 2 or any(type(i) is not int for i in entry)
                   for entry in created)):
        raise ValueError("Invalid application receipt. No changes made.")
    for path, data in originals.items():
        _check_source(root, path, data, modes[path])
    receipt.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="axiom patch", description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("show", "apply", "undo", "reconcile"),
                        help="Use reconcile to clear an application receipt after a complete external revert")
    parser.add_argument("project", type=Path, help="Original project directory")
    parser.add_argument("id", help="Full proposal ID printed by --save-proposal")
    parser.add_argument("--test", action="append", help="After apply, run an explicit test without a shell (up to five)")
    args = parser.parse_args(argv)
    if args.test and args.action != "apply":
        parser.error("--test requires patch apply")
    try:
        tests = parse_tests(args.test)
        if not re.fullmatch(r"[0-9a-f]{64}", args.id):
            raise ValueError("Enter the complete proposal ID.")
        root = args.project.resolve(strict=True)
        raw = _read(_store() / f"{args.id}.json")
        if hashlib.sha256(raw).hexdigest() != args.id:
            raise ValueError("Proposal contents changed. No project files were modified.")
        originals, changed, modes = _decode(root, raw)
        if args.action == "show":
            print(render_diff(root, originals, changed), end="")
            return 0
        # Serialize overlapping Axiom proposals, including receipt updates. Never hold this lock for tests.
        with _private_file(STORE / ".lock", create=True) as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("Another Axiom patch is in progress. Retry shortly.") from error
            if args.action == "reconcile":
                _reconcile(root, args.id, originals, modes)
                print("Verified the original files and cleared the application receipt. Project files unchanged.")
                return 0
            _change(root, args.id, args.action == "undo", originals, changed, modes)
            if args.action == "undo":
                print("Undid the reviewed patch.")
                return 0
            versions = {path: target_version(path) for path in changed}
        print("Applied the reviewed patch. To undo:", _command("undo", root, args.id))
        status, _ = run_checks(root, tests, expected=changed, versions=versions)
        if status:
            print("Test failed. The patch remains applied. No repair was generated.", file=sys.stderr)
        return status
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Axiom patch: {safe_text(str(error))}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Axiom patch interrupted. Check project files before retrying.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
