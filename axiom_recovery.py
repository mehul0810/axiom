"""Recover a model from a pinned public revision without modifying it in place."""

from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile

import axiom_hub as hub
import axiom_models as registry


def source(key, spec):
    """Read identity only. Hashes, paths and runtime settings are rebuilt from the Hub."""
    if spec.get("pinned_eval"):
        dest = registry._directory(registry.MODELS_DIR / key)
        return dest, spec["repo"], registry.pinned_snapshot(key)[0], registry.model_kind(spec), None

    dest = registry._directory(registry.LIBRARY / key)
    path = dest / "install.json"
    if path.is_symlink() or (path.exists() and path.stat().st_nlink != 1):
        raise ValueError("Refusing a linked installation record.")
    if not path.exists():
        if spec.get("revision"):
            return dest, spec["repo"], spec["revision"], registry.model_kind(spec), None
        if key == "qwen35-9b" and (registry.MODELS_DIR / key).exists():
            raise ValueError("Cannot repair an unverified legacy installation.")
        raise ValueError(f"No saved revision for {key}. Check the name or use ./axiom models download.")
    try:
        entry = registry.read_object(path)
    except ValueError:
        # A catalog pin is sufficient even when install.json was truncated.
        # Never infer a custom revision, or override a conflicting identity below.
        if spec.get("revision") and path.is_file():
            return dest, spec["repo"], spec["revision"], registry.model_kind(spec), None
        raise
    if entry.get("source") == "local":
        raise ValueError("Local imports cannot be repaired from the Hub. Import the original files under a new name.")
    repo = hub.validate_repo(entry.get("repo"))
    revision = hub.validate_revision(entry.get("revision"))
    kind = entry.get("kind")
    if (entry.get("key") != key or type(entry.get("version")) is not int or entry["version"] != 1
            or not revision or kind not in ("text", "vision", "image")
            or (spec and (repo != spec["repo"] or kind != registry.model_kind(spec)
                          or spec.get("revision") and revision != spec["revision"]))):
        raise ValueError(f"Cannot establish the original repository, kind and revision for {key}.")
    return dest, repo, revision, kind, entry


def inventory(dest, files, pinned, *, verify=False):
    """Reject unknown entries before staging. Recheck the same tree before switching."""
    prefix = "" if pinned else "snapshot/"
    allowed = {prefix + name: name for name in files}
    directories = {prefix + name.split("/")[0] for name in files if "/" in name}
    if not pinned:
        directories.add("snapshot")
        allowed["install.json"] = None
    state = {}
    damaged = set(files)

    def remember(name, info):
        state[name] = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    def visit(fd, base):
        with os.scandir(fd) as entries:
            for entry in entries:
                rel = base + entry.name
                info = entry.stat(follow_symlinks=False)
                remember(rel, info)
                if stat.S_ISDIR(info.st_mode):
                    if pinned and rel == ".cache":
                        # Older setup versions created this. Retain it with the original.
                        continue
                    if rel in directories:
                        child = os.open(entry.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                        try:
                            visit(child, rel + "/")
                        finally:
                            os.close(child)
                        continue
                if rel not in allowed or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("Unexpected entry or link in model directory. Original left intact.")
                name = allowed[rel]
                if verify and name:
                    try:
                        hub._verify_file(fd, entry.name, name, files[name])
                    except ValueError:
                        continue
                    damaged.remove(name)

    registry._directory(dest)
    if dest.exists():
        fd = os.open(dest, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            remember("", os.fstat(fd))
            visit(fd, "")
        finally:
            os.close(fd)
    return state, damaged


def assemble(plan, snapshot, target, damaged, *, configs=None):
    """Fetch just missing or bad files, then verify the merged, private copy."""
    need = {name: meta for name, meta in plan["files"].items()
            if name in damaged and not (configs and (configs / name).is_file())}
    if need:
        hub.download_plan({**plan, "files": need, "size": hub.manifest_size(need)}, target)
    for name in plan["files"].keys() - need.keys():
        src = configs if configs and (configs / name).is_file() else snapshot
        out = target / name
        out.parent.mkdir(exist_ok=True)
        shutil.copyfile(src / name, out, follow_symlinks=False)
    hub.verify_files(target, plan["files"])


@contextmanager
def staging(dest, *, prefix=None):
    # Do not let TemporaryDirectory delete the old model after a successful swap,
    # even if a signal arrives immediately after the system call.
    path = Path(tempfile.mkdtemp(prefix=prefix or f".repair-{dest.name}-", dir=dest.parent))
    identity = path.stat()
    try:
        yield path
    finally:
        if path.exists() and os.path.samestat(identity, path.lstat()):
            shutil.rmtree(path)


def publish(ready, dest, *, existing):
    """Exchange complete directories, or atomically create a missing destination."""
    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(ready), os.fsencode(dest)
    if sys.platform == "darwin":
        # renamex_np: RENAME_SWAP or RENAME_EXCL
        result = libc.renamex_np(src, dst, 2 if existing else 4)
    elif sys.platform == "linux" and hasattr(libc, "renameat2"):
        # renameat2: AT_FDCWD, RENAME_EXCHANGE or RENAME_NOREPLACE
        result = libc.renameat2(-100, src, -100, dst, 2 if existing else 1)
    else:
        raise ValueError("This platform cannot safely exchange model directories.")
    if result:
        error = ctypes.get_errno()
        raise OSError(error, f"Could not switch model directories: {os.strerror(error)}")
