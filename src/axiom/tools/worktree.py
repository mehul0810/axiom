"""Isolated Git worktree management for safe multi-step agent edits."""

from pathlib import Path
import subprocess


def _git(repo, *args):
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, check=False,
    )
    if res.returncode != 0:
        raise RuntimeError((res.stderr or res.stdout).strip() or f"git {' '.join(args)} failed")
    return res.stdout.strip()


def create_worktree(repo, target_dir, branch=None, base="HEAD"):
    """Create an isolated worktree without modifying the caller's working tree."""
    target = Path(target_dir).resolve()
    if target.exists():
        raise ValueError(f"Worktree target already exists: {target}")
    if branch:
        _git(repo, "worktree", "add", "-b", branch, str(target), base)
    else:
        _git(repo, "worktree", "add", "--detach", str(target), base)
    return target


def create_agent_worktree(repo, target_dir):
    """Use only committed files from HEAD, leaving the result available for review."""
    root = Path(repo).resolve(strict=True)
    target = Path(target_dir).expanduser()
    if target.is_symlink():
        raise ValueError("Choose a new worktree directory outside the project.")
    target = target.resolve()
    if root != Path(_git(root, "rev-parse", "--show-toplevel")).resolve():
        raise ValueError("--worktree requires the project to be the repository root.")
    if root in target.parents or target == root:
        raise ValueError("Choose a worktree directory outside the project.")
    return create_worktree(root, target)


def remove_worktree(repo, target_dir, force=False):
    args = ["worktree", "remove"]
    if force:
        args.append("--force")
    args.append(str(Path(target_dir).resolve()))
    _git(repo, *args)


def list_worktrees(repo):
    out = _git(repo, "worktree", "list", "--porcelain")
    items, current = [], {}
    for line in out.splitlines():
        if not line:
            if current:
                items.append(current)
                current = {}
        elif " " in line:
            k, v = line.split(" ", 1)
            current[k] = v
        else:
            current[line] = True
    if current:
        items.append(current)
    return items
