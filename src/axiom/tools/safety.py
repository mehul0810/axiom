"""Canonical repo-relative path validation and secret-file exclusions."""

from pathlib import Path

SKIP_DIRS = {
    ".git", ".venv", "venv", "node_modules", "local",
    "__pycache__", ".pytest_cache", "dist", "build", "target",
}
SKIP_NAMES = {
    ".env", ".env.local", "credentials.json", "secrets.json",
    "id_rsa", "id_ed25519",
}
ROLE_MARKERS = ("<|im_start|>", "<|im_end|>")


def safe_target(root, raw_path, allow_local=False):
    """Resolve a path strictly inside root, blocking traversal, secrets, and symlinks."""
    root_path = Path(root).resolve()
    rel = Path(raw_path)
    if rel.is_absolute() or any(part == ".." or part.lower() == ".git" for part in rel.parts):
        raise ValueError("Path must be relative and stay inside the workspace.")
    if rel.name.lower() in SKIP_NAMES:
        raise ValueError("Refusing to access credential file.")
    if not allow_local and any(part in SKIP_DIRS for part in rel.parts[:-1]):
        raise ValueError("Path is inside an excluded directory.")
    current = root_path
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("Symlink paths are not allowed.")
    resolved_parent = current.parent.resolve()
    if resolved_parent != root_path and root_path not in resolved_parent.parents:
        raise ValueError("Resolved path escapes the workspace.")
    return current
